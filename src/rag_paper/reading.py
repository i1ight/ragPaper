"""Address local originals exclusively by verified catalog content ID."""

from __future__ import annotations

import base64
import hashlib
import re
from dataclasses import asdict
from pathlib import Path
from functools import lru_cache

import fitz

from rag_paper.catalog import Catalog
from rag_paper.indexer import find_skip_markers_for_file


@lru_cache(maxsize=2)
def _verified_bytes(path, pid, signature):
    """Reuse one verified snapshot across byte-range requests while file identity is unchanged."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != pid or b"%PDF-" not in data[:1024]:
        raise ValueError("PDF changed")
    return data


def original(library: Catalog, prefix: str):
    config = library.config
    with library.db() as db:
        pid = library.resolve(db, prefix)["id"]
        paths = [Path(r[0]) for r in db.execute("SELECT path FROM files WHERE paper=?", (pid,))]
    for path in paths:
        try:
            resolved = path.resolve(strict=True)
            if resolved != path or path.suffix.lower() != ".pdf" or not path.is_file():
                continue
            if not any(path.is_relative_to(root) for root in config.paper_dirs):
                continue
            if find_skip_markers_for_file(config, path):
                continue
            stat = path.stat()
            signature = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            # Do not retain particularly large documents in the cache.
            fetch = (
                _verified_bytes if stat.st_size <= 64 * 1024 * 1024 else _verified_bytes.__wrapped__
            )
            return pid, path.name, fetch(path, pid, signature)
        except (OSError, ValueError):
            continue
    raise ValueError("No permitted, unchanged PDF available. Check roots, markers and index.")


def pdf_part(library, paper_id, offset=0, length=49152):
    if not library.config.mcp.allow_pdf:
        raise ValueError("PDF downloads disabled")
    if not 1 <= length <= 1048576 or offset < 0:
        raise ValueError("Use a nonnegative byte offset and length 1..1048576")
    pid, name, data = original(library, paper_id)
    if offset >= len(data):
        raise ValueError("Offset past end of file")
    end = min(offset + length, len(data))
    return dict(
        paper_id=pid,
        file_name=name,
        mime_type="application/pdf",
        offset=offset,
        total_bytes=len(data),
        next_offset=end if end < len(data) else None,
        data_base64=base64.b64encode(data[offset:end]).decode("ascii"),
    )


HEADING = re.compile(
    r"^(?:(?:\d+(?:\.\d+)*|[IVX]+)[.)]?\s+)?(abstract|introduction|background|related work[s]?|methods?|methodology|approach|experiments?|results?|discussion|conclusions?|references|bibliography|appendix|摘要|权利要求书|技术领域|背景技术|发明内容|具体实施方式)\b",
    re.I,
)


def pages(library, paper_id):
    _, _, data = original(library, paper_id)
    with fitz.open(stream=data, filetype="pdf") as doc:
        return [p.get_text() for p in doc]


def outline(texts):
    result = []
    for i, text in enumerate(texts, 1):
        for match in re.finditer(r"[^\n]+", text):
            line = match[0].strip().removeprefix("(57)")
            heading = HEADING.match(line)
            if heading and (len(line) <= 75 or heading[1].lower() in ("abstract", "摘要")):
                result.append(dict(section=heading[1], page=i, offset=match.start()))
    return result


def read(
    library,
    paper_id,
    start_page=1,
    end_page=None,
    section=None,
    query=None,
    max_chars=12000,
    offset=0,
):
    texts = pages(library, paper_id)
    end_page = end_page or len(texts)
    if not 1 <= start_page <= end_page <= len(texts) or not 1 <= max_chars <= 100000 or offset < 0:
        raise ValueError("Invalid page range, offset or character budget")
    if section:
        headings = outline(texts)
        start = next(
            (i for i, h in enumerate(headings) if h["section"].casefold() == section.casefold()),
            None,
        )
        if start is None:
            raise ValueError("Section not found. Check get_paper_outline.")
        h = headings[start]
        start_page = h["page"]
        end_page = len(texts)
        if start + 1 < len(headings):
            following = headings[start + 1]
            end_page = following["page"]
            texts[end_page - 1] = texts[end_page - 1][: following["offset"]]
        texts[start_page - 1] = texts[start_page - 1][h["offset"] :]
    parts = []
    for page in range(start_page, end_page + 1):
        text = texts[page - 1]
        if query:
            hits = list(re.finditer(re.escape(query), text, re.I))
            if not hits:
                continue
            text = "\n…\n".join(text[max(0, m.start() - 250) : m.end() + 250] for m in hits[:20])
        parts.append(f"[Page {page}]\n{text}")
    value = "\n".join(parts)
    end = offset + max_chars
    return dict(
        text=value[offset:end], next_offset=end if end < len(value) else None, page_count=len(texts)
    )


def suggest(library, paper_id):
    from rag_paper.enrichment import (
        _build_provider_clients,
        _lookup_work_with_fallback,
        target_from_document,
    )
    from rag_paper.enrichment_cache import MetadataEnrichmentCache

    config = library.config
    if not config.metadata_enrichment.enabled:
        raise ValueError("Provider lookups disabled")
    pid, name, data = original(library, paper_id)
    meta = library.get(pid)["metadata"]
    with fitz.open(stream=data, filetype="pdf") as doc:
        first = doc[0].get_text()
    target = target_from_document(Path(name), meta, first)
    clients = _build_provider_clients(config.metadata_enrichment)
    cache = MetadataEnrichmentCache(config.metadata_cache_path)
    try:
        match, failed = _lookup_work_with_fallback(
            clients, config.metadata_enrichment, cache, target, meta, force=False, reverify=True
        )
        return dict(
            candidate=asdict(match[0]) if match else None,
            verdict=asdict(match[1]) if match else None,
            provider_failed=failed,
            current_doi=meta.get("doi"),
        )
    finally:
        cache.close()
        for client in clients.values():
            client.close()
