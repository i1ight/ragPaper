"""Local-only quality checks and conservative PDF metadata repair."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from uuid import uuid4

from rag_paper.arxiv import parse_arxiv
from rag_paper.catalog import delta, fields
from rag_paper.enrichment import DOI_RE
from rag_paper.pdf import extract_pdf_text
from rag_paper.reading import original
from rag_paper.title_quality import is_trusted_title

REPARSE_FIELDS = {
    "title",
    "authors",
    "year",
    "arxiv_id",
    "arxiv_version",
    "arxiv_category",
    "preprint_year",
    "patent_id",
}
BREAKS = ("-", "‐", "\u00ad")


def _ids(library, paper_id, limit, offset):
    if offset < 0 or (limit is not None and limit < 1):
        raise ValueError("Invalid batch range")
    with library.db() as db:
        if paper_id is not None:
            return [library.resolve(db, paper_id)["id"]]
        return [
            row[0]
            for row in db.execute(
                "SELECT id FROM papers WHERE EXISTS (SELECT 1 FROM files WHERE paper=id) "
                "ORDER BY id LIMIT ? OFFSET ?",
                (limit if limit is not None else -1, offset),
            )
        ]


def _issues(meta):
    required = ["title", "authors", "year"]
    if not meta.get("patent_id"):
        required.append("doi")
    for key in required:
        if not meta.get(key):
            yield f"missing_{key}"
    title = meta.get("title")
    if title:
        if not is_trusted_title(title):
            yield "invalid_title"
        elif title.rstrip().endswith(BREAKS):
            yield "truncated_title"
    if meta.get("doi") and not DOI_RE.fullmatch(str(meta["doi"])):
        yield "invalid_doi"
    if meta.get("arxiv_id"):
        if not parse_arxiv(str(meta["arxiv_id"])):
            yield "invalid_arxiv_id"
        elif not meta.get("preprint_year"):
            yield "missing_preprint_year"
    for key in ("year", "preprint_year"):
        value = meta.get(key)
        if value is not None and (type(value) is not int or not 1000 <= value <= 2100):
            yield f"invalid_{key}"


def quality(library, *, paper_id=None, limit=None, offset=0):
    ids = _ids(library, paper_id, limit, offset)
    counts = Counter()
    findings = []
    with library.db() as db:
        for pid in ids:
            row = library.resolve(db, pid)
            meta = json.loads(row["metadata"])
            issues = list(_issues(meta))
            if db.execute(
                "SELECT 1 FROM identifiers a JOIN identifiers b ON a.kind=b.kind AND a.value=b.value "
                "WHERE a.paper=? AND a.kind='doi' AND b.paper<>a.paper AND EXISTS "
                "(SELECT 1 FROM files WHERE paper=b.paper)",
                (pid,),
            ).fetchone():
                issues.append("shared_doi")
            if db.execute("SELECT 1 FROM sync_tasks WHERE paper=?", (pid,)).fetchone():
                issues.append("sync_pending")
            if db.execute(
                "SELECT 1 FROM reviews WHERE paper=? AND status='pending'", (pid,)
            ).fetchone():
                issues.append("pending_review")
            if issues:
                counts.update(issues)
                findings.append(dict(paper_id=pid, title=meta.get("title"), issues=issues))
    return dict(checked=len(ids), flagged=len(findings), counts=dict(counts), papers=findings)


def _proposal(meta, parsed, protected, selected):
    patch = {}
    current_id = parse_arxiv(str(meta.get("arxiv_id") or ""))
    new_id = parse_arxiv(str(parsed.get("arxiv_id") or ""))
    if meta.get("arxiv_id") and (not current_id or not new_id or current_id[0] != new_id[0]):
        protected.update({"arxiv_version", "arxiv_category", "preprint_year"})
    for key in sorted(selected - protected):
        value = parsed.get(key)
        old = meta.get(key)
        if not value or old == value:
            continue
        if key == "title":
            if not is_trusted_title(value) or value.endswith(BREAKS):
                continue
            if old and is_trusted_title(old):
                if not old.rstrip().endswith(BREAKS):
                    continue
                prefix = old.rstrip()[:-1].casefold()
                if not value.casefold().startswith(prefix):
                    continue
        elif old:
            continue
        patch[key] = value
    return patch


def _one(library, pid, selected, apply, batch):
    state = library.get(pid)
    if state["sync_pending"]:
        return dict(status="skipped", reason="sync_pending")
    with library.db() as db:
        if db.execute(
            "SELECT 1 FROM reviews WHERE paper=? AND status='pending'", (pid,)
        ).fetchone():
            return dict(status="skipped", reason="pending_review")
        protected = set(state["locked"])
        for (diff,) in db.execute(
            "SELECT diff FROM changes WHERE paper=? AND actor IN ('agent','review')", (pid,)
        ):
            protected.update(json.loads(diff))
    _, name, data = original(library, pid)
    document = extract_pdf_text(Path(name), first_page_pdf=data)
    if not document.text:
        return dict(status="skipped", reason="no_first_page_text")
    parsed = fields(document.metadata)
    meta = state["metadata"]
    patch = _proposal(meta, parsed, protected, selected)
    if not patch:
        return dict(status="unchanged")
    after = {**meta, **patch}
    diff = delta(meta, after)
    if not apply:
        return dict(status="preview", diff=diff)
    with library.db(True) as db:
        row = library.resolve(db, pid)
        if row["revision"] != state["revision"] or set(json.loads(row["locked"])) & patch.keys():
            raise ValueError("Catalog changed during parsing")
        library.save(db, pid, after, "reparse", "Verified PDF first page", batch)
    return dict(status="synced" if library.sync(pid) else "sync_pending", diff=diff)


def reparse(library, *, apply=False, paper_id=None, limit=None, offset=0, fields=""):
    if type(apply) is not bool:
        raise ValueError("Expected a boolean apply flag")
    selected = {s.strip() for s in fields.split(",") if s.strip()} if fields else REPARSE_FIELDS
    if not selected or selected - REPARSE_FIELDS:
        raise ValueError("Supported fields: " + ", ".join(sorted(REPARSE_FIELDS)))
    ids = _ids(library, paper_id, limit, offset)
    batch = uuid4().hex if apply else ""
    counts = Counter()
    details = []
    for pid in ids:
        try:
            item = _one(library, pid, selected, apply, batch)
        except (ValueError, OSError, RuntimeError) as exc:
            item = dict(status="failed", reason=str(exc))
        counts[item["status"]] += 1
        if item["status"] != "unchanged":
            details.append(dict(paper_id=pid, **item))
    return dict(checked=len(ids), apply=apply, batch=batch, counts=dict(counts), papers=details)
