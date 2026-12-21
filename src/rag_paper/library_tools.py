"""MCP surface for the library. Approval and locks remain local CLI operations."""

from __future__ import annotations

from functools import wraps
from typing import Any
from uuid import uuid4

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, ConfigDict, Field

from rag_paper.catalog import Catalog
from rag_paper.network import Permissions
from rag_paper.reading import original, outline, pages, pdf_part, read, suggest


class Edit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    paper_id: str
    expected_revision: int
    updates: dict[str, Any] = Field(default_factory=dict)
    clear: list[str] = Field(default_factory=list)
    add_tags: list[str] = Field(default_factory=list)
    remove_tags: list[str] = Field(default_factory=list)
    reason: str = ""


def register_library_tools(mcp: FastMCP, library: Catalog, grant: Permissions):
    @mcp.tool()
    def get_paper(paper_id: str) -> dict[str, Any]:
        """Read canonical metadata, filenames, locks and current revision by SHA-256 or unique 8+ hex prefix."""
        return library.get(paper_id)

    @mcp.tool()
    def list_papers(
        limit: int = 50,
        offset: int = 0,
        missing: list[str] | None = None,
        all_tags: list[str] | None = None,
        any_tags: list[str] | None = None,
        exclude_tags: list[str] | None = None,
        include_children: bool = False,
    ) -> list[dict[str, Any]]:
        """Page through distinct PDF hashes. Match any missing field and combine AND/OR/NOT tags. Use / for hierarchy."""
        return library.search(
            missing, all_tags, any_tags, exclude_tags, include_children, limit, offset
        )

    @mcp.tool()
    def list_tags() -> list[dict[str, Any]]:
        """Return canonical labels, usage counts and aliases."""
        return library.tags()

    @mcp.tool()
    def get_metadata_history(paper_id: str) -> list[dict[str, Any]]:
        """Field changes with old/new values, revision, actor, batch and evidence."""
        return library.history(paper_id)

    @mcp.tool()
    def audit_library() -> dict[str, Any]:
        """Report duplicate copies, conflicting identifiers, missing files, invalid titles and sync issues."""
        return library.audit()

    @mcp.tool()
    def get_citation_graph(paper_id: str, depth: int = 1) -> dict[str, Any]:
        """Incoming and outgoing local edges up to five hops. Ambiguous targets are excluded."""
        return library.graph(paper_id, depth)

    @mcp.tool()
    def suggest_paper_metadata(paper_id: str) -> dict[str, Any]:
        """Verify DOI or look up title using configured external providers. Returns evidence without applying changes."""
        return suggest(library, paper_id)

    @mcp.tool()
    def get_paper_outline(paper_id: str) -> list[dict[str, Any]]:
        """Heuristic section headings and 1-based page numbers from the PDF."""
        return outline(pages(library, paper_id))

    @mcp.tool()
    def read_paper(
        paper_id: str,
        start_page: int = 1,
        end_page: int | None = None,
        section: str | None = None,
        query: str | None = None,
        max_chars: int = 12000,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Read 1-based pages or a named section (including Abstract/References). Optional literal search and character pagination."""
        return read(library, paper_id, start_page, end_page, section, query, max_chars, offset)

    @mcp.tool()
    def get_chunk_neighbors(chunk_id: str, radius: int = 1) -> list[dict[str, Any]]:
        """Read ordered body chunks on either side of one indexed chunk, radius 0..5."""
        store = library.store
        chunk = store.get_chunk(chunk_id)
        if not chunk or "chunk_index" not in chunk["metadata"] or not 0 <= radius <= 5:
            raise ValueError("Expected a body chunk and radius 0..5")
        m = chunk["metadata"]
        result = store.list_chunks(where={"source_path": m["source_path"]})
        return sorted(
            [
                dict(chunk_id=k, text=t, index=v["chunk_index"], page=v.get("page_start"))
                for k, t, v in zip(result["ids"], result["documents"], result["metadatas"])
                if "chunk_index" in v and abs(v["chunk_index"] - m["chunk_index"]) <= radius
            ],
            key=lambda x: x["index"],
        )

    @mcp.tool()
    def suggest_tags(paper_id: str) -> list[dict[str, Any]]:
        """Suggest existing labels or aliases found in the title, abstract or first page with supporting text."""
        import re

        paper = library.get(paper_id)["metadata"]
        evidence = [
            paper.get("title", ""),
            paper.get("abstract", ""),
            read(library, paper_id, 1, 1)["text"],
        ]
        matches = []
        for tag in library.tags():
            if tag["label"] in paper.get("tags", []):
                continue
            terms = [tag["label"].split("/")[-1], *(tag["aliases"] or "").split(",")]
            pattern = (
                r"(?<![a-z0-9])(?:" + "|".join(re.escape(t) for t in terms if t) + r")(?![a-z0-9])"
            )
            for text in evidence:
                hit = re.search(pattern, text, re.I)
                if hit:
                    matches.append(
                        dict(
                            tag=tag["label"],
                            evidence=text[max(0, hit.start() - 50) : hit.end() + 50],
                        )
                    )
                    break
        return matches

    @mcp.tool()
    def compare_papers(
        paper_ids: list[str],
        section: str | None = None,
        query: str | None = None,
        max_tokens: int = 4000,
    ) -> dict[str, Any]:
        """Build a balanced evidence set for 1..10 papers with page markers. Token budget covers returned text only (cl100k_base)."""
        import tiktoken

        if not 1 <= len(paper_ids) <= 10 or not 100 <= max_tokens <= 32000:
            raise ValueError("Expected 1..10 papers and 100..32000 tokens")
        encoding = tiktoken.get_encoding("cl100k_base")
        result = {}
        for pid in paper_ids:
            record = library.get(pid)
            text = read(library, pid, section=section, query=query, max_chars=100000)["text"]
            tokens = encoding.encode_ordinary(text)
            budget = max_tokens // len(paper_ids)
            result[record["paper_id"]] = dict(
                title=record["metadata"].get("title"),
                text=encoding.decode(tokens[:budget]),
                truncated=len(tokens) > budget,
            )
        return result

    if grant.pdf:

        @mcp.tool()
        def get_paper_pdf(paper_id: str, offset: int = 0, length: int = 49152) -> dict[str, Any]:
            """Download original PDF bytes as base64. Decode each part, follow next_offset until null, verify SHA-256 equals paper_id. Max 1 MiB per part."""
            return pdf_part(library, paper_id, offset, length)

        @mcp.resource("paper://pdf/{paper_id}", mime_type="application/pdf")
        def pdf_resource(paper_id: str) -> bytes:
            """Original indexed PDF, verified against its SHA-256."""
            return original(library, paper_id)[2]

    if not grant.edits:
        return

    def write_tool(fn):
        @wraps(fn)
        def guarded(*args, **kwargs):
            if not library.write_gate.acquire(blocking=False):
                raise ValueError("Library write in progress. Retry after the current job.")
            try:
                return fn(*args, **kwargs)
            finally:
                library.write_gate.release()

        return mcp.tool()(guarded)

    @write_tool
    def update_paper_metadata(
        paper_id: str,
        expected_revision: int,
        updates: dict[str, Any] | None = None,
        clear: list[str] | None = None,
        reason: str = "",
        dry_run: bool = True,
        add_tags: list[str] | None = None,
        remove_tags: list[str] | None = None,
    ) -> dict[str, Any]:
        """Preview or submit a patch. Use updates for doi/title/year/authors/venue etc., clear for removal, add_tags/remove_tags for label changes. Supply evidence in reason. Existing bibliographic values and DOI conflicts require CLI review."""
        return library.edit(
            paper_id, expected_revision, updates, clear, reason, dry_run, add_tags, remove_tags
        )

    @write_tool
    def batch_update_metadata(edits: list[Edit], dry_run: bool = True) -> dict[str, Any]:
        """Preview or submit up to 100 independent edits. Each result has its own status."""
        if not 1 <= len(edits) <= 100:
            raise ValueError("Batch size must be 1..100")
        batch = uuid4().hex
        results = []
        for edit in edits:
            try:
                results.append(library.edit(**edit.model_dump(), batch=batch, dry_run=dry_run))
            except ValueError as exc:
                results.append({"paper_id": edit.paper_id, "error": str(exc)})
        return dict(batch=batch, results=results)

    @write_tool
    def revert_metadata_change(
        paper_id: str,
        expected_revision: int,
        change_id: int,
        fields: list[str] | None = None,
        dry_run: bool = True,
    ) -> dict[str, Any]:
        """Undo selected fields of a history entry unless changed again. Usual review rules apply."""
        return library.edit(
            paper_id, expected_revision, undo=change_id, undo_fields=fields, dry_run=dry_run
        )

    @write_tool
    def merge_tags(old: str, new: str, dry_run: bool = True) -> dict[str, Any]:
        """Rename or merge an exact label across papers, retaining its old name as an alias."""
        return library.rename(old, new, dry_run)

    @write_tool
    def repair_paper_index(paper_id: str) -> dict[str, Any]:
        """Resync canonical metadata and abstract for one paper. Missing body chunks require CLI reindexing."""
        return library.repair(paper_id)

    @write_tool
    def retry_library_sync() -> dict[str, bool]:
        """Retry pending SQLite to Chroma updates without changing canonical values."""
        return library.retry()
