"""SQLite authority for indexed PDFs. Chroma is a retryable projection."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path


from rag_paper.config import AppConfig
from rag_paper.manifest import IndexManifest, file_sha256
from rag_paper.metadata import load_paper_metadata, metadata_for_pdf
from rag_paper.store import ChromaPaperStore, normalize_metadata
from rag_paper.title_quality import is_trusted_title

SCHEMA = """
CREATE TABLE IF NOT EXISTS papers(
 id TEXT PRIMARY KEY, revision INTEGER NOT NULL, metadata TEXT NOT NULL,
 locked TEXT NOT NULL DEFAULT '[]');
CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, paper TEXT REFERENCES papers);
CREATE INDEX IF NOT EXISTS file_paper ON files(paper);
CREATE TABLE IF NOT EXISTS identifiers(paper TEXT REFERENCES papers, kind TEXT, value TEXT,
 PRIMARY KEY(paper,kind));
CREATE INDEX IF NOT EXISTS identifier_lookup ON identifiers(kind,value);
CREATE TABLE IF NOT EXISTS authors(paper TEXT REFERENCES papers, position INTEGER, name TEXT,
 PRIMARY KEY(paper,position));
CREATE TABLE IF NOT EXISTS tags(name TEXT PRIMARY KEY, label TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS aliases(alias TEXT PRIMARY KEY, name TEXT REFERENCES tags);
CREATE TABLE IF NOT EXISTS paper_tags(paper TEXT REFERENCES papers, name TEXT REFERENCES tags,
 PRIMARY KEY(paper,name));
CREATE INDEX IF NOT EXISTS tag_lookup ON paper_tags(name,paper);
CREATE TABLE IF NOT EXISTS citations(paper TEXT REFERENCES papers, kind TEXT, value TEXT,
 PRIMARY KEY(paper,kind,value));
CREATE INDEX IF NOT EXISTS citation_lookup ON citations(kind,value);
CREATE TABLE IF NOT EXISTS changes(id INTEGER PRIMARY KEY, paper TEXT REFERENCES papers,
 revision INTEGER, actor TEXT, reason TEXT, batch TEXT, diff TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE INDEX IF NOT EXISTS history_lookup ON changes(paper,revision);
CREATE TABLE IF NOT EXISTS reviews(id INTEGER PRIMARY KEY, paper TEXT REFERENCES papers,
 revision INTEGER, patch TEXT, reason TEXT, status TEXT DEFAULT 'pending', created TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS sync_tasks(paper TEXT PRIMARY KEY REFERENCES papers,
 revision INTEGER, error TEXT DEFAULT '', attempts INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS metadata_only_tasks(
 paper TEXT PRIMARY KEY REFERENCES sync_tasks(paper) ON DELETE CASCADE);
"""
IDS = ("doi", "arxiv_id", "openalex_id", "patent_id")
REFS = {"referenced_dois": "doi", "referenced_work_ids": "openalex_id"}
LISTS = {"authors", "tags", *REFS, "related_work_ids"}
FIELDS = {
    *IDS,
    "preprint_year",
    "arxiv_version",
    "arxiv_category",
    *LISTS,
    "title",
    "year",
    "venue",
    "container_title",
    "publisher",
    "url",
    "abstract",
    "cited_by_count",
    "metadata_source",
    "metadata_enriched_at",
    "external_url",
}
EDITABLE = FIELDS - {"metadata_source", "metadata_enriched_at", "cited_by_count"}
DEPENDENT = {
    "url",
    "external_url",
    "openalex_id",
    "abstract",
    *REFS,
    "related_work_ids",
    "cited_by_count",
    "metadata_source",
    "metadata_enriched_at",
    "container_title",
    "publisher",
}


def items(value):
    if isinstance(value, str):
        return [s.strip() for s in re.split("[,;]", value) if s.strip()]
    return value or []


def normalize_id(value):
    return re.sub(
        r"^(?:https?://(?:dx\.)?doi.org/|doi:\s*|https?://openalex.org/)", "", value.strip().lower()
    )


def fields(meta):
    result = {k: v for k, v in meta.items() if k in FIELDS and v not in (None, "", [])}
    for key in LISTS & result.keys():
        result[key] = items(result[key])
    if result.get("doi"):
        result["doi"] = normalize_id(result["doi"])
    return result


def delta(before, after):
    return {
        k: [before.get(k), after.get(k)]
        for k in before.keys() | after.keys()
        if before.get(k) != after.get(k)
    }


class Catalog:
    def __init__(self, config: AppConfig, store: ChromaPaperStore | None = None):
        self.config = config
        self.write_gate = threading.Lock()
        self.store = store
        self.path = config.chroma_dir / f"{config.chroma.collection}.library.sqlite3"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.db() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def db(self, write=False):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield db
        finally:
            db.close()

    @staticmethod
    def resolve(db, prefix):
        prefix = prefix.lower()
        if not re.fullmatch("[0-9a-f]{8,64}", prefix):
            raise ValueError("Expected SHA-256 or at least 8 hex digits")
        rows = db.execute(
            "SELECT * FROM papers WHERE id>=? AND id<? LIMIT 2", (prefix, prefix + "g")
        ).fetchall()
        if len(rows) != 1:
            raise ValueError("Ambiguous SHA-256 prefix" if rows else "Unknown paper")
        return rows[0]

    def get(self, paper_id):
        with self.db() as db:
            row = self.resolve(db, paper_id)
            pid = row["id"]
            task = db.execute(
                "SELECT revision,error,attempts FROM sync_tasks WHERE paper=?", (pid,)
            ).fetchone()
            return dict(
                paper_id=pid,
                revision=row["revision"],
                metadata=json.loads(row["metadata"]),
                locked=json.loads(row["locked"]),
                sync_pending=dict(task) if task else None,
                files=[
                    Path(x[0]).name
                    for x in db.execute("SELECT path FROM files WHERE paper=?", (pid,))
                ],
            )

    def metadata_map(self):
        legacy = load_paper_metadata(self.config.metadata_path)
        with self.db() as db:
            for path, pid, data in db.execute(
                "SELECT path,id,metadata FROM files JOIN papers ON paper=id"
            ):
                legacy[path] = {
                    **json.loads(data),
                    "paper_id": pid,
                    "source_path": path,
                    "file_name": Path(path).name,
                }
        return legacy

    @staticmethod
    def tag(db, label):
        if (
            not isinstance(label, str)
            or not label.strip()
            or len(label) > 100
            or re.search(r"[,;\n]", label)
        ):
            raise ValueError("Invalid tag")
        name = label.strip().casefold()
        row = db.execute(
            "SELECT label FROM tags WHERE name=COALESCE((SELECT name FROM aliases WHERE alias=?),?)",
            (name, name),
        ).fetchone()
        return row[0] if row else label.strip()

    def save(self, db, pid, meta, actor, reason, batch="", force_sync=False):
        row = db.execute("SELECT * FROM papers WHERE id=?", (pid,)).fetchone()
        before = json.loads(row["metadata"]) if row else {}
        meta = fields(meta)
        if "tags" in meta:
            labels = {}
            for label in meta["tags"]:
                label = self.tag(db, label)
                labels.setdefault(label.casefold(), label)
            meta["tags"] = list(labels.values())
        diff = delta(before, meta)
        revision = row["revision"] if row else 0
        if diff or not row:
            revision += 1
            db.execute(
                """INSERT INTO papers(id,revision,metadata) VALUES(?,?,?)
              ON CONFLICT(id) DO UPDATE SET revision=excluded.revision,metadata=excluded.metadata""",
                (pid, revision, json.dumps(meta, ensure_ascii=False)),
            )
            for table in ("authors", "identifiers", "citations", "paper_tags"):
                db.execute(f"DELETE FROM {table} WHERE paper=?", (pid,))
            db.executemany(
                "INSERT INTO authors VALUES(?,?,?)",
                [(pid, i, v) for i, v in enumerate(meta.get("authors", []))],
            )
            db.executemany(
                "INSERT INTO identifiers VALUES(?,?,?)",
                [(pid, k, normalize_id(meta[k])) for k in IDS if meta.get(k)],
            )
            db.executemany(
                "INSERT OR IGNORE INTO citations VALUES(?,?,?)",
                [(pid, kind, normalize_id(v)) for k, kind in REFS.items() for v in meta.get(k, [])],
            )
            for label in meta.get("tags", []):
                db.execute("INSERT OR IGNORE INTO tags VALUES(?,?)", (label.casefold(), label))
                db.execute("INSERT INTO paper_tags VALUES(?,?)", (pid, label.casefold()))
            db.execute(
                "INSERT INTO changes(paper,revision,actor,reason,batch,diff) VALUES(?,?,?,?,?,?)",
                (pid, revision, actor, reason, batch, json.dumps(diff, ensure_ascii=False)),
            )
        if diff or not row or force_sync:
            db.execute(
                "INSERT OR REPLACE INTO sync_tasks(paper,revision) VALUES(?,?)", (pid, revision)
            )
            # REPLACE cascades the previous marker. Keep retries metadata-only
            # across restarts, without changing existing sync_tasks schemas.
            if actor == "reparse":
                db.execute("INSERT INTO metadata_only_tasks(paper) VALUES(?)", (pid,))
        return revision

    def register(self, path, pid, meta):
        with self.db(True) as db:
            row = db.execute("SELECT metadata,locked FROM papers WHERE id=?", (pid,)).fetchone()
            if row:
                old = json.loads(row[0])
                known = db.execute(
                    "SELECT 1 FROM files WHERE path=? AND paper=?", (str(path), pid)
                ).fetchone()
                if known or "tags" in json.loads(row["locked"]):
                    meta = old
                else:
                    meta = {**old, "tags": old.get("tags", []) + items(meta.get("tags"))}
            self.save(db, pid, meta, "index", "PDF import", force_sync=True)
            db.execute("INSERT OR REPLACE INTO files VALUES(?,?)", (str(path), pid))

    def import_index(self, apply=False):
        """Migrate existing indexed records without re-embedding their body chunks."""
        manifest = IndexManifest(self.config.chroma_dir / "index_manifest.json")
        legacy = load_paper_metadata(self.config.metadata_path)
        payload = self.store.collection.get(include=["metadatas"])
        sources = {}
        for m in payload["metadatas"]:
            if m and m.get("source_path") and m.get("chunk_type") != "abstract":
                sources.setdefault(m["source_path"], m)
        report = {"eligible": 0, "skipped": [], "pending": []}
        for source, m in sources.items():
            path = Path(source)
            entry = manifest.get(path)
            if not path.is_file() or not entry or file_sha256(path) != entry.get("sha256"):
                report["skipped"].append(path.name)
                continue
            report["eligible"] += 1
            if apply:
                pid = entry["sha256"]
                self.register(path, pid, {**m, **metadata_for_pdf(legacy, path)})
                if not self.sync(pid):
                    report["pending"].append(pid)
        return report

    def sync(self, pid):
        """Serialize projection with edits. Leave the committed job in place on failure."""
        with self.db(True) as db:
            job = db.execute("SELECT * FROM sync_tasks WHERE paper=?", (pid,)).fetchone()
            if not job:
                return True
            try:
                meta = json.loads(self.resolve(db, pid)["metadata"])
                paths = db.execute("SELECT path FROM files WHERE paper=?", (pid,)).fetchall()
                if not paths:
                    raise ValueError("No indexed copies")
                metadata_only = db.execute(
                    "SELECT 1 FROM metadata_only_tasks WHERE paper=?", (pid,)
                ).fetchone()
                for (path,) in paths:
                    if metadata_only:
                        self.project_metadata(path, pid, meta)
                    else:
                        self.project(path, pid, meta)
                manifest = self.config.chroma_dir / "index_manifest.json"
                if manifest.exists():
                    manifest.touch()
                else:
                    IndexManifest(manifest).save()
            except Exception as exc:
                db.execute(
                    "UPDATE sync_tasks SET attempts=attempts+1,error=? WHERE paper=?",
                    (type(exc).__name__, pid),
                )
                return False
            db.execute("DELETE FROM sync_tasks WHERE paper=?", (pid,))
            return True

    def project_metadata(self, path, pid, meta):
        """Patch existing metadata only. Even abstract text and vectors stay intact."""
        collection = self.store.collection
        payload = collection.get(where={"source_path": path}, include=["metadatas"])
        rows = payload["metadatas"]
        if not any(m.get("chunk_type") != "abstract" for m in rows):
            raise ValueError("Missing indexed body")
        if any(m.get("paper_id", pid) != pid for m in rows):
            raise ValueError("Index content ID mismatch")
        shared = normalize_metadata({**meta, "paper_id": pid})
        collection.update(ids=payload["ids"], metadatas=[shared for _ in rows])

    def project(self, path, pid, meta):
        from rag_paper.enrichment import _build_abstract_chunk

        collection = self.store.collection
        payload = collection.get(where={"source_path": path}, include=["metadatas", "documents"])
        ids, updates, obsolete = [], [], []
        shared = normalize_metadata({**meta, "paper_id": pid})
        abstract = _build_abstract_chunk(
            {**meta, "paper_id": pid, "file_name": Path(path).name}, Path(path)
        )
        found = False
        for cid, m, text in zip(payload["ids"], payload["metadatas"], payload["documents"]):
            if m.get("chunk_type") == "abstract":
                if not abstract or cid != abstract.id:
                    obsolete.append(cid)
                    continue
                found = text == abstract.text
            ids.append(cid)
            updates.append({**{k: None for k in (FIELDS & m.keys()) - shared.keys()}, **shared})
        if not any(m.get("chunk_type") != "abstract" for m in payload["metadatas"]):
            raise ValueError("Missing indexed body")
        if abstract and not found:
            self.store.upsert_chunks([abstract])
        collection.update(ids=ids, metadatas=updates)
        self.store.delete_chunk_ids(obsolete)

    def retry(self):
        with self.db() as db:
            ids = [x[0] for x in db.execute("SELECT paper FROM sync_tasks")]
        return {pid: self.sync(pid) for pid in ids}

    def edit(
        self,
        paper_id,
        expected_revision,
        updates=None,
        clear=None,
        reason="",
        dry_run=True,
        add_tags=None,
        remove_tags=None,
        batch="",
        review_id=None,
        undo=None,
        undo_fields=None,
    ):
        from rag_paper.enrichment import DOI_RE

        with self.db(True) as db:
            row = self.resolve(db, paper_id)
            pid = row["id"]
            if not db.execute("SELECT 1 FROM files WHERE paper=?", (pid,)).fetchone():
                raise ValueError("No indexed copies")
            if row["revision"] != expected_revision:
                raise ValueError("Revision conflict. Fetch the current paper before editing.")
            before = json.loads(row["metadata"])
            patch = dict(updates or {})
            clear = set(clear or [])
            if review_id is not None:
                review = db.execute(
                    "SELECT * FROM reviews WHERE id=? AND status='pending'", (review_id,)
                ).fetchone()
                if not review or review["paper"] != pid or review["revision"] != expected_revision:
                    raise ValueError("Missing or stale review")
                patch = json.loads(review["patch"])
                clear = {k for k, v in patch.items() if v is None}
                patch = {k: v for k, v in patch.items() if v is not None}
                reason = review["reason"]
            if undo is not None:
                change = db.execute(
                    "SELECT * FROM changes WHERE id=? AND paper=?", (undo, pid)
                ).fetchone()
                if not change or change["actor"] == "index":
                    raise ValueError("Unknown or initial change")
                diff = json.loads(change["diff"])
                if undo_fields and set(undo_fields) - diff.keys():
                    raise ValueError("Field not present in change")
                for key in undo_fields or diff:
                    old, new = diff[key]
                    if before.get(key) != new:
                        raise ValueError("Field changed since this edit")
                    if old is None:
                        clear.add(key)
                    else:
                        patch[key] = old
                reason = f"Revert {undo}"
            allowed = FIELDS if undo or review_id else EDITABLE
            if (patch.keys() | clear) - allowed or clear & patch.keys():
                raise ValueError("Unknown, reserved or contradictory fields")
            for k, v in patch.items():
                if k in LISTS:
                    valid = isinstance(v, list) and all(isinstance(x, str) and x.strip() for x in v)
                elif k in ("year", "preprint_year", "cited_by_count"):
                    valid = type(v) is int and (k == "cited_by_count" or 1000 <= v <= 2100)
                else:
                    valid = isinstance(v, str) and bool(v.strip())
                if not valid:
                    raise ValueError(f"Invalid {k}. Use clear to remove a field.")
            if "doi" in patch:
                patch["doi"] = normalize_id(patch["doi"])
                if not DOI_RE.fullmatch(patch["doi"]):
                    raise ValueError("Invalid DOI")
            if "title" in patch and not is_trusted_title(patch["title"]):
                raise ValueError("Unreliable title")
            after = {**before, **patch}
            for k in clear:
                after.pop(k, None)
            if before.get("doi") and before["doi"] != after.get("doi") and not undo:
                for k in DEPENDENT - patch.keys():
                    after.pop(k, None)
            if add_tags or remove_tags or "tags" in patch:
                remove = {self.tag(db, s).casefold() for s in remove_tags or []}
                labels = {}
                for label in after.get("tags", []) + (add_tags or []):
                    label = self.tag(db, label)
                    if label.casefold() not in remove:
                        labels.setdefault(label.casefold(), label)
                after["tags"] = list(labels.values())
            after = fields(after)
            diff = delta(before, after)
            if diff.keys() & set(json.loads(row["locked"])):
                raise ValueError("Locked field. Unlock via local CLI first.")
            conflict = (
                "doi" in diff
                and after.get("doi")
                and db.execute(
                    "SELECT 1 FROM identifiers WHERE kind='doi' AND value=? AND paper<>?",
                    (after["doi"], pid),
                ).fetchone()
            )
            needs_review = bool(
                conflict
                or any(k != "tags" and k in before for k in diff)
                or (
                    "doi" in diff
                    and (
                        not reason.strip()
                        or re.fullmatch(r"10\.18653/v1/\d{4}\.[a-z-]+", after.get("doi", ""))
                    )
                )
            )
            result = dict(
                paper_id=pid, revision=expected_revision, diff=diff, requires_review=needs_review
            )
            if dry_run or not diff:
                return {**result, "status": "preview" if dry_run else "unchanged"}
            if needs_review and review_id is None:
                rid = db.execute(
                    "INSERT INTO reviews(paper,revision,patch,reason) VALUES(?,?,?,?)",
                    (
                        pid,
                        expected_revision,
                        json.dumps({k: b for k, (_, b) in diff.items()}),
                        reason,
                    ),
                ).lastrowid
                return {**result, "review_id": rid, "status": "pending_review"}
            if review_id is not None:
                db.execute("UPDATE reviews SET status='approved' WHERE id=?", (review_id,))
            result["revision"] = self.save(
                db, pid, after, "review" if review_id else "agent", reason, batch
            )
        return {**result, "status": "synced" if self.sync(pid) else "sync_pending"}

    def history(self, paper_id):
        with self.db() as db:
            pid = self.resolve(db, paper_id)["id"]
            return [
                {**dict(r), "diff": json.loads(r["diff"])}
                for r in db.execute(
                    "SELECT * FROM changes WHERE paper=? ORDER BY revision DESC", (pid,)
                )
            ]

    def reviews(self):
        with self.db() as db:
            return [
                {**dict(r), "patch": json.loads(r["patch"])}
                for r in db.execute("SELECT * FROM reviews WHERE status='pending' ORDER BY id")
            ]

    def decide(self, rid, approve):
        with self.db(True) as db:
            r = db.execute(
                "SELECT * FROM reviews WHERE id=? AND status='pending'", (rid,)
            ).fetchone()
            if not r:
                raise ValueError("Unknown pending review")
            if not approve:
                db.execute("UPDATE reviews SET status='rejected' WHERE id=?", (rid,))
                return {"status": "rejected"}
        return self.edit(r["paper"], r["revision"], review_id=rid, dry_run=False)

    def lock(self, prefix, names):
        if set(names) - EDITABLE:
            raise ValueError("Unknown fields")
        with self.db(True) as db:
            pid = self.resolve(db, prefix)["id"]
            db.execute("UPDATE papers SET locked=? WHERE id=?", (json.dumps(names), pid))

    def search(
        self,
        missing=None,
        all_tags=None,
        any_tags=None,
        exclude=None,
        children=False,
        limit=50,
        offset=0,
    ):
        if set(missing or []) - FIELDS or not 1 <= limit <= 500 or offset < 0:
            raise ValueError("Invalid fields or page")
        where = ["EXISTS (SELECT 1 FROM files WHERE paper=p.id)"]
        args = []
        with self.db() as db:
            if missing:
                where.append(
                    "("
                    + " OR ".join(f"json_extract(metadata,'$.{k}') IS NULL" for k in missing)
                    + ")"
                )
            for tags, join, neg in [
                (all_tags, " AND ", ""),
                (any_tags, " OR ", ""),
                (exclude, " AND ", "NOT "),
            ]:
                clauses = []
                for label in tags or []:
                    name = self.tag(db, label).casefold()
                    cond = "name=?"
                    args.append(name)
                    if children:
                        cond += " OR (name>=? AND name<?)"
                        args.extend([name + "/", name + "0"])
                    clauses.append(
                        f"{neg}EXISTS(SELECT 1 FROM paper_tags WHERE paper=p.id AND ({cond}))"
                    )
                if clauses:
                    where.append("(" + join.join(clauses) + ")")
            rows = db.execute(
                "SELECT * FROM papers p WHERE "
                + " AND ".join(where)
                + " ORDER BY id LIMIT ? OFFSET ?",
                [*args, limit, offset],
            )
            return [
                dict(
                    paper_id=r["id"],
                    revision=r["revision"],
                    **{
                        k: v
                        for k, v in json.loads(r["metadata"]).items()
                        if k
                        in {
                            "title",
                            "year",
                            "tags",
                            "authors",
                            "preprint_year",
                            "arxiv_version",
                            "arxiv_category",
                            *IDS,
                        }
                    },
                )
                for r in rows
            ]

    def tags(self):
        with self.db() as db:
            return [
                dict(r)
                for r in db.execute("""SELECT label,count(paper) AS uses,
             (SELECT group_concat(alias) FROM aliases WHERE aliases.name=t.name) AS aliases
             FROM tags t LEFT JOIN paper_tags USING(name) GROUP BY t.name ORDER BY uses DESC,label""")
            ]

    def rename(self, old, new, dry_run=True):
        with self.db(True) as db:
            label = self.tag(db, new)
            key = label.casefold()
            old = self.tag(db, old).casefold()
            if key == old or not db.execute("SELECT 1 FROM tags WHERE name=?", (old,)).fetchone():
                raise ValueError("Unknown or identical tag")
            rows = db.execute(
                "SELECT * FROM papers JOIN paper_tags ON id=paper WHERE name=?", (old,)
            ).fetchall()
            if dry_run:
                return {"affected": len(rows)}
            db.execute("INSERT OR IGNORE INTO tags VALUES(?,?)", (key, label))
            for row in rows:
                if "tags" in json.loads(row["locked"]):
                    raise ValueError("Locked tags")
                m = json.loads(row["metadata"])
                m["tags"] = [label if x.casefold() == old else x for x in m["tags"]]
                self.save(db, row["id"], m, "agent", f"Merge {old} into {label}")
            db.execute("UPDATE aliases SET name=? WHERE name=?", (key, old))
            db.execute("DELETE FROM tags WHERE name=?", (old,))
            db.execute("INSERT INTO aliases VALUES(?,?)", (old, key))
        return {"affected": len(rows), "pending": [r["id"] for r in rows if not self.sync(r["id"])]}

    def repair(self, prefix):
        with self.db(True) as db:
            row = self.resolve(db, prefix)
            pid = row["id"]
            db.execute(
                "INSERT OR REPLACE INTO sync_tasks(paper,revision) VALUES(?,?)",
                (pid, row["revision"]),
            )
        return {"paper_id": pid, "synced": self.sync(pid)}

    def audit(self):
        with self.db() as db:
            duplicates = [
                dict(r)
                for r in db.execute(
                    "SELECT paper,count(*) AS copies FROM files GROUP BY paper HAVING count(*)>1"
                )
            ]
            conflicts = [
                dict(r)
                for r in db.execute(
                    "SELECT kind,value,group_concat(paper) AS papers FROM identifiers GROUP BY kind,value HAVING count(*)>1"
                )
            ]
            files = dict(db.execute("SELECT path,paper FROM files"))
            missing = [
                dict(paper_id=pid, file_name=Path(p).name)
                for p, pid in files.items()
                if not Path(p).is_file()
            ]
            active = set(files.values())
            canonical = {
                pid: normalize_metadata(json.loads(meta))
                for pid, meta in db.execute("SELECT id,metadata FROM papers")
                if pid in active
            }
            invalid = [pid for pid, m in canonical.items() if not is_trusted_title(m.get("title"))]
            missing_counts = {
                key: sum(not m.get(key) for m in canonical.values())
                for key in ("doi", "authors", "year", "tags")
            }
            review_count = db.execute(
                "SELECT count(*) FROM reviews WHERE status='pending'"
            ).fetchone()[0]
            tasks = [dict(r) for r in db.execute("SELECT * FROM sync_tasks")]
        indexed = self.store.collection.get(include=["metadatas"])["metadatas"]
        paths = {m.get("source_path") for m in indexed if m}
        return dict(
            paper_count=len(canonical),
            file_count=len(files),
            missing_counts=missing_counts,
            pending_reviews=review_count,
            copies=duplicates,
            conflicts=conflicts,
            missing_files=missing,
            invalid_titles=invalid,
            pending=tasks,
            missing_index=[files[p] for p in files.keys() - paths],
            inconsistent_chunks=sum(
                not m
                or not m.get("paper_id")
                or files.get(m.get("source_path")) != m.get("paper_id")
                or {k: v for k, v in m.items() if k in FIELDS} != canonical.get(m.get("paper_id"))
                for m in indexed
            ),
        )

    def graph(self, prefix, depth=1):
        if not 1 <= depth <= 5:
            raise ValueError("Depth must be 1..5")
        with self.db() as db:
            pid = self.resolve(db, prefix)["id"]
            links = db.execute("""WITH unique_ids AS (
              SELECT kind,value,min(paper) AS target FROM identifiers WHERE paper IN (SELECT paper FROM files)
              GROUP BY kind,value HAVING count(*)=1)
              SELECT DISTINCT paper,target FROM citations JOIN unique_ids USING(kind,value)
              WHERE paper<>target AND paper IN (SELECT paper FROM files)""").fetchall()
            seen = {pid}
            edges = set()
            for _ in range(depth):
                edges.update((a, b) for a, b in links if a in seen or b in seen)
                seen.update(x for e in edges for x in e)
            # Bibliographic coupling and co-citations include external works.
            shared = db.execute(
                """SELECT b.paper,count(*) AS common FROM citations a
                JOIN citations b USING(kind,value) WHERE a.paper=? AND b.paper<>?
                GROUP BY b.paper ORDER BY common DESC LIMIT 20""",
                (pid, pid),
            ).fetchall()
            cocited = db.execute(
                """SELECT c.kind,c.value,count(DISTINCT c.paper) AS sources
                FROM citations c WHERE c.paper IN (
                    SELECT DISTINCT a.paper FROM citations a JOIN identifiers i USING(kind,value)
                    WHERE i.paper=? AND (SELECT count(*) FROM identifiers x
                        WHERE x.kind=i.kind AND x.value=i.value)=1)
                AND NOT EXISTS(SELECT 1 FROM identifiers i WHERE i.paper=? AND i.kind=c.kind AND i.value=c.value)
                GROUP BY c.kind,c.value ORDER BY sources DESC LIMIT 20""",
                (pid, pid),
            ).fetchall()
            external = db.execute(
                """SELECT kind,value FROM citations c WHERE c.paper=? AND
                NOT EXISTS(SELECT 1 FROM identifiers i WHERE i.kind=c.kind AND i.value=c.value)""",
                (pid,),
            ).fetchall()
            return {
                "shared_references": [dict(r) for r in shared],
                "co_cited": [dict(r) for r in cocited],
                "missing_references": [dict(r) for r in external],
                "edges": sorted(edges),
                "nodes": [
                    {
                        "paper_id": x,
                        "title": json.loads(self.resolve(db, x)["metadata"]).get("title"),
                    }
                    for x in sorted(seen)
                ],
            }

    def ingest(self, path, previous, current):
        """Merge only fields changed by CLI enrichment, preserving concurrent edits."""
        with self.db(True) as db:
            row = db.execute(
                "SELECT * FROM papers JOIN files ON id=paper WHERE path=?", (str(path),)
            ).fetchone()
            if not row:
                return None
            pid = row["id"]
            meta = json.loads(row["metadata"])
            locked = set(json.loads(row["locked"]))
            if previous.get("paper_id", pid) != pid:
                raise ValueError("File was replaced during metadata lookup")
            edits = delta(fields(previous), fields(current))
            if "doi" in edits and ("doi" in locked or meta.get("doi") != edits["doi"][0]):
                return False
            for key, (old, new) in edits.items():
                if key in locked or meta.get(key) != old:
                    continue
                if new is None:
                    meta.pop(key, None)
                else:
                    meta[key] = new
            self.save(db, pid, meta, "cli", "Metadata refresh", force_sync=True)
        return self.sync(pid)


def catalog_for(config):
    from rag_paper.embeddings import build_embedding_provider

    return Catalog(
        config,
        ChromaPaperStore(
            config.chroma_dir, config.chroma.collection, build_embedding_provider(config)
        ),
    )
