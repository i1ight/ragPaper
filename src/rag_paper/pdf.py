from __future__ import annotations

from pathlib import Path

import re

import pymupdf

from rag_paper.arxiv import arxiv_metadata
from rag_paper.models import PaperDocument
from rag_paper.title_quality import is_trusted_title, join_title_lines, pick_title_line


def extract_pdf_text(
    path: Path,
    extra_metadata: dict[str, object] | None = None,
    *,
    first_page_pdf: bytes | None = None,
) -> PaperDocument:
    metadata = {
        "source_path": str(path.resolve()),
        "file_name": path.name,
    }
    if extra_metadata:
        metadata.update(extra_metadata)

    metadata.update(source_path=str(path.resolve()), file_name=path.name)
    pages: list[str] = []
    with (
        pymupdf.open(path)
        if first_page_pdf is None
        else pymupdf.open(stream=first_page_pdf, filetype="pdf")
    ) as doc:
        if doc.metadata:
            pdf_title = doc.metadata.get("title")
            if pdf_title and not metadata.get("title") and is_trusted_title(pdf_title):
                metadata["title"] = join_title_lines(pdf_title.splitlines())
            if doc.metadata.get("author") and not metadata.get("authors"):
                metadata["authors"] = [doc.metadata["author"]]
        if len(doc):
            first = doc[0].get_text()
            patent = re.search(r"\(54\)发明名称\s*([^\n]+)", first)
            if patent:
                metadata.setdefault("title", patent[1].strip())
                if re.fullmatch(r"CN\d+[AB]", path.stem):
                    metadata.setdefault("patent_id", path.stem)
                inventors = re.search(r"\(72\)发明人\s*(.+?)\(74\)", first, re.S)
                if inventors:
                    metadata.setdefault("authors", inventors[1].split())
                grant = re.search(r"CN\s*\d+\s*B\s*(\d{4})\.", first)
                if grant:
                    metadata.setdefault("year", int(grant[1]))
            if not patent:
                for key, value in arxiv_metadata(
                    path.stem, first, str(metadata.get("arxiv_id") or "")
                ).items():
                    metadata.setdefault(key, value)
                publication = re.search(
                    r"(?im)^\s*Published as a conference paper at [^\n]{1,60}?\b((?:19|20)\d{2})\b",
                    first[:600],
                )
                if publication:
                    metadata.setdefault("year", int(publication[1]))
            if not is_trusted_title(metadata.get("title")) or (
                not (extra_metadata or {}).get("title")
                and str(metadata.get("title")).endswith(("-", "‐", "\u00ad"))
            ):
                # Multi-line titles often span separate blocks of identical font size.
                lines = []
                for block in doc[0].get_text("dict", flags=0)["blocks"]:
                    for line in block.get("lines", []):
                        spans = line["spans"]
                        text = "".join(s["text"] for s in spans).strip()
                        if text and line["bbox"][1] < doc[0].rect.height * 0.45:
                            lines.append((max(s["size"] for s in spans), text))
                size = max((n for n, t in lines if is_trusted_title(t)), default=0)
                parts = []
                for n, t in lines:
                    if n < size - 0.5:
                        continue
                    if is_trusted_title(t) or (
                        parts and parts[-1].endswith(("-", "‐", "\u00ad")) and t.isalpha()
                    ):
                        parts.append(t)
                candidate = join_title_lines(parts)
                if size >= 13 and is_trusted_title(candidate):
                    metadata["title"] = candidate
        metadata["page_count"] = doc.page_count
        for page_number, page in enumerate(doc, start=1):
            if first_page_pdf is not None and page_number > 1:
                break
            text = page.get_text("text")
            if text.strip():
                pages.append(f"\n\n[Page {page_number}]\n{text}")

    text = "".join(pages).strip()
    if not is_trusted_title(metadata.get("title")):
        metadata.pop("title", None)
        inferred_title = pick_title_line(
            text.splitlines(), file_name=path.name if first_page_pdf is None else ""
        )
        if inferred_title:
            metadata["title"] = inferred_title

    return PaperDocument(path=path, text=text, metadata=metadata)
