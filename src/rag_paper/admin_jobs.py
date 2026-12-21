"""Server-side local administration. These operations are never registered as MCP tools."""

from __future__ import annotations

import time
from typing import Protocol
from dataclasses import asdict
from collections import deque
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from rag_paper.citation_graph import build_citation_graph
from rag_paper.dedup import run_dedup_report
from rag_paper.enrichment import discover_enrichment_targets, enrich_targets
from rag_paper.indexer import (
    INDEX_LOG_ROWS,
    IndexProgress,
    record_index_status,
    refresh_chunk_metadata,
    run_indexing,
)
from rag_paper.inspection import ChromaInspector
from rag_paper.local_admin import BUSY, AdminError, forward, writer
from rag_paper.maintenance import quality, reparse
from rag_paper.metadata import metadata_for_pdf
from rag_paper.logging import import_log_window, logger
from rag_paper.retrieval import HybridRetriever, result_to_dict


class Channel(Protocol):
    def ask(self, kind, data): ...
    def emit(self, state, value): ...


class Direct:
    def __init__(self, prompt, progress):
        self.ask = prompt
        self.progress = progress

    def emit(self, state, value):
        if state == "progress" and self.progress:
            self.progress(value)


def submit(config, request, *, prompt=None, progress=None):
    """Decide the writer once, before opening Chroma. Never replay an IPC failure."""
    try:
        with writer(config, optional=True) as owned:
            if not owned:
                return forward(config, request, prompt=prompt, progress=progress)
            retriever = HybridRetriever(config)
            try:
                return handle_request(retriever, request, Direct(prompt, progress))
            finally:
                retriever.close()
    except (ValueError, OSError) as exc:
        raise AdminError(str(exc)) from exc


class IndexOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    force: bool = False
    only_new: bool = False
    retry_failed: bool = False
    skip_enrichment: bool = False
    file_path: str | None = None
    max_files: int | None = Field(default=None, ge=0)
    update_metadata_only: bool = False


def _index(retriever, options, yes, channel, live):
    config = retriever.config
    opts = IndexOptions.model_validate(options)
    if sum([opts.file_path is not None, opts.retry_failed, opts.update_metadata_only]) > 1:
        raise ValueError("Choose one of --file, --retry-failed and --update-metadata-only.")
    started = time.monotonic()

    def markers(hits):
        if not channel.ask("markers", [asdict(h) for h in hits]):
            raise ValueError("Import cancelled.")

    def plan(value):
        if not channel.ask("plan", asdict(value)):
            raise ValueError("Import cancelled.")

    lines = deque(maxlen=INDEX_LOG_ROWS)
    latest = None

    def progress(event):
        nonlocal latest
        latest = event
        channel.emit("progress", {**asdict(event), "log_lines": tuple(lines)})

    def log_line(line):
        lines.append(line)
        if latest is not None:
            progress(latest)

    # Buffer scan messages until confirmation so Live never obscures the prompt.
    with import_log_window(log_line if live else None):
        if opts.update_metadata_only:
            summary = refresh_chunk_metadata(
                config, store=retriever.store, on_progress=progress if live else None
            )
        else:
            summary = run_indexing(
                config,
                store=retriever.store,
                restrict_roots=retriever.resident,
                **opts.model_dump(exclude={"update_metadata_only"}),
                confirm_plan=None if yes else plan,
                confirm_skip_markers=markers,
                on_progress=progress,
            )
        if latest is None and lines:
            progress(IndexProgress("Scanned", "", 0, 0))
    mode = opts.model_dump()
    mode["file"] = Path(opts.file_path).name if opts.file_path else None
    del mode["file_path"]
    if retriever.resident:
        logger.info(
            "index.completed",
            duration_ms=round((time.monotonic() - started) * 1000),
            indexed_files=getattr(summary, "indexed_files", None),
            skipped_files=getattr(summary, "skipped_files", None),
            skip_enrichment=opts.skip_enrichment,
            update_metadata_only=opts.update_metadata_only,
        )
    record_index_status(
        config,
        command="index",
        duration_seconds=time.monotonic() - started,
        total_chunks=retriever.store.count(),
        mode=mode,
        result=asdict(summary),
    )
    return asdict(summary)


def _enrich(
    library,
    channel,
    yes,
    *,
    file_path=None,
    max_files=None,
    force=False,
    reverify=False,
    dry_run=False,
):
    config = library.config
    if file_path and not ChromaInspector(config, library.store).has_indexed_source(Path(file_path)):
        raise ValueError("PDF is not indexed yet. Run rag-paper index first.")
    metadata = library.metadata_map()
    previous = metadata.copy()
    targets = discover_enrichment_targets(config, metadata, file_path=file_path)
    if max_files is not None:
        targets = targets[:max_files]
    if not yes and not channel.ask("enrich", len(targets)):
        raise ValueError("Enrichment cancelled.")
    summary = enrich_targets(
        config, targets, metadata_map=metadata, force=force, reverify=reverify, dry_run=dry_run
    )
    if not dry_run:
        for target in targets:
            old = metadata_for_pdf(previous, target.path)
            new = metadata_for_pdf(metadata, target.path)
            if old != new:
                library.ingest(target.path, old, new)
    return asdict(summary)


def _delete(inspector, channel, *, selector, limit):
    details = inspector.details(selector, limit=limit)
    if not details:
        raise ValueError(f"Indexed paper not found: {selector}")
    candidates = [
        dict(
            source_path=d.source_path,
            file_name=d.file_name,
            title=d.title,
            chunk_count=d.chunk_count,
            doi=d.doi,
        )
        for d in details
    ]
    selected = channel.ask("delete", candidates)
    confirmed = [d for d in details if d.source_path in selected]
    if not confirmed:
        return None
    result = inspector.delete_details(confirmed)
    return dict(deleted_papers=result.deleted_papers, deleted_chunks=result.deleted_chunks)


def maintenance(library, action, *, paper_id=None, fields="", review_id=None):
    if action == "retry":
        return library.retry()
    if action == "lock":
        if not paper_id:
            raise ValueError("Provide --paper-id")
        library.lock(paper_id, [x.strip() for x in fields.split(",") if x.strip()])
        return library.get(paper_id)
    if action in ("approve", "reject"):
        if not review_id:
            raise ValueError("Provide --review-id")
        return library.decide(review_id, action == "approve")
    raise ValueError("Unknown local operation")


def handle_request(retriever: HybridRetriever, request: dict, channel: Channel):
    config = retriever.config
    library = retriever.library
    action = request["action"]
    options = request.get("options", {})
    path = options.get("file_path")
    if path is not None:
        pdf = Path(path).resolve()
        if retriever.resident and not any(pdf.is_relative_to(root) for root in config.paper_dirs):
            raise ValueError("PDF must be inside a configured paper root.")
        options["file_path"] = str(pdf)
    # Reads reuse the server cache and never invalidate it.
    if action == "search":
        return [result_to_dict(hit) for hit in retriever.search(**options)]
    if action == "list":
        return asdict(ChromaInspector(config, retriever.store).summarize(**options))
    if action == "show":
        return [asdict(d) for d in ChromaInspector(config, retriever.store).details(**options)]
    if action == "quality":
        return quality(library, **options)
    if action == "audit":
        return library.audit()
    if action == "reviews":
        return library.reviews()
    if action == "export":
        return library.metadata_map()
    if action == "dedup":
        return asdict(run_dedup_report(config, **options))
    if action == "graph":
        return asdict(build_citation_graph(config))
    yes = request.get("yes") is True or config.indexing.assume_yes
    if not library.write_gate.acquire(blocking=False):
        raise ValueError(BUSY)
    try:
        if action == "reparse":
            return reparse(library, **options)
        if action == "index":
            return _index(retriever, options, yes, channel, request.get("live") is True)
        if action == "enrich":
            return _enrich(library, channel, yes, **options)
        if action == "delete":
            return _delete(ChromaInspector(config, retriever.store), channel, **options)
        if action == "migrate":
            return library.import_index(options["apply"])
        return maintenance(library, action, **options)
    finally:
        try:
            retriever.invalidate()
        finally:
            library.write_gate.release()
