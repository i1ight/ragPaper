"""Use a real Chroma store and local IPC, with deterministic offline embeddings."""

import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from contextlib import contextmanager

import pymupdf
import pytest

from click.testing import CliRunner
from rag_paper.cli import cli
from rag_paper.admin_jobs import handle_request, submit
from rag_paper.config import load_config
from rag_paper.embeddings import OllamaEmbeddingProvider
from rag_paper.local_admin import AdminError, admin_worker, writer
from rag_paper.mcp_server import _server_for_retriever
from rag_paper.retrieval import HybridRetriever


@pytest.fixture
def library(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    def vectors(self, texts):
        for text in texts:
            yield [float(word in text) for word in ("Alpha", "Beta", "Gamma")]

    monkeypatch.setattr(OllamaEmbeddingProvider, "iter_embeddings", vectors)
    cfg = tmp_path / "config.json"
    cfg.write_text(
        json.dumps(
            dict(
                data_dir=str(tmp_path / "data"),
                papers=[dict(root_path=str(tmp_path / "papers"), tags=["Local"])],
                metadata_enrichment=dict(enabled=False),
                dedup=dict(enabled=False),
                reranker=dict(enabled=False),
            )
        ),
        encoding="utf-8",
    )
    config = load_config(cfg)
    config.pdf_dir.mkdir()
    return config, cfg


def pdf(path, title):
    with pymupdf.open() as doc:
        doc.new_page().insert_textbox((60, 80, 450, 660), (title + " research paper. ") * 10)
        path.write_bytes(doc.tobytes())


@contextmanager
def running(config):
    with writer(config):
        r = HybridRetriever(config)
        r.resident = True
        try:
            with admin_worker(config, lambda req, channel: handle_request(r, req, channel)):
                yield r
        finally:
            r.close()


def test_live_import_and_replacement(library):
    config, cfg = library
    pdf(config.pdf_dir / "a.pdf", "Alpha")
    job = dict(action="index", yes=True)
    assert submit(config, job)["indexed_files"] == 1
    with running(config) as r:
        assert "Alpha" in r.search("Alpha")[0].text
        file = config.pdf_dir / "b.pdf"
        pdf(file, "Beta")
        # The subprocess has no embedding mock. Only the running server can embed.
        child = subprocess.run(
            [
                sys.executable,
                "-m",
                "rag_paper.cli",
                "index",
                "--config",
                str(cfg),
                "--file",
                str(file),
                "--yes",
            ],
            env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
            capture_output=True,
            text=True,
            timeout=40,
        )
        assert child.returncode == 0, child.stderr
        assert "running rag-paper server" in child.stderr
        assert "Beta" in r.store.query_vector("Beta", 1)["documents"][0][0]
        assert "Beta" in r.search("Beta", tag="Local")[0].text
        corpus = r._get_bm25_corpus()
        for args in (
            ["search", "Beta"],
            ["list-indexed-papers", "--compact"],
            ["show-indexed-paper", "b.pdf"],
            ["library", "audit"],
        ):
            command = CliRunner().invoke(cli, [*args, "--config", str(cfg)])
            assert command.exit_code == 0, command.exception
            assert "running rag-paper server" in command.output
        assert r._get_bm25_corpus() is corpus
        count = r.store.count()
        pdf(file, "Gamma")
        assert submit(config, job)["indexed_files"] == 1
        assert r.store.count() == count
        assert "Gamma" in r.store.query_vector("Gamma", 1)["documents"][0][0]
        assert "Gamma" in r.search("Gamma")[0].text
        assert corpus is not r._get_bm25_corpus()
        assert all("Beta" not in doc for doc in r.store.list_chunks()["documents"])
        result = submit(
            config,
            dict(action="delete", options=dict(selector="b.pdf", limit=1)),
            prompt=lambda kind, rows: [rows[0]["source_path"]],
        )
        assert result["deleted_papers"] == 1
        assert r.store.count() == 1 and file.exists()
    assert submit(config, job)["indexed_files"] == 1


def test_busy_and_isolation(library, tmp_path):
    config, cfg = library
    with writer(config):
        with pytest.raises(AdminError, match="busy"):
            submit(config, dict(action="index"))
        with pytest.raises(AdminError, match="already in use"):
            with writer(config):
                pytest.fail("second owner")
    with running(config) as r:
        other = load_config(cfg)
        other.chroma.collection = "other"
        with pytest.raises(AdminError, match="matching server"):
            submit(other, dict(action="index"))
        outside = tmp_path / "private.pdf"
        pdf(outside, "Alpha")
        with pytest.raises(AdminError, match="configured paper root"):
            submit(config, dict(action="index", yes=True, options=dict(file_path=str(outside))))
        server = _server_for_retriever(config, r)
        tools = {tool.name for tool in asyncio.run(server.list_tools())}
        assert "update_paper_metadata" in tools
        assert not tools.intersection(
            {"index", "delete_indexed_paper", "import_pdf", "enrich_metadata"}
        )
        with r.library.write_gate:
            with pytest.raises(AdminError, match="Another library write"):
                submit(config, dict(action="index", yes=True))
            with pytest.raises(Exception, match="Library write in progress"):
                asyncio.run(server.call_tool("retry_library_sync", {}))
        assert r.store.count() == 0


def test_live_progress_and_confirmation(library, monkeypatch):
    config, _ = library
    pdf(config.pdf_dir / "a.pdf", "Alpha")
    with running(config) as r:
        job = dict(action="index")
        with pytest.raises(AdminError, match="cancelled"):
            submit(config, job, prompt=lambda kind, data: False)
        assert r.store.count() == 0
        events = []
        original = r.store.replace_body

        def slow(*args, **kwargs):
            deadline = time.monotonic() + 3
            while not events and time.monotonic() < deadline:
                time.sleep(0.02)
            assert events, "no progress before write"
            return original(*args, **kwargs)

        monkeypatch.setattr(r.store, "replace_body", slow)

        def confirm(kind, data):
            assert kind == "plan" and data["total_files"] == 1
            with pytest.raises(AdminError, match="Another library write"):
                submit(config, dict(action="retry"))
            return True

        assert submit(config, job, prompt=confirm, progress=events.append)["indexed_files"] == 1
        assert events[0]["processed"] == 0 and events[-1]["processed"] == 1


def test_restart_does_not_replay_abandoned_request(library):
    from rag_paper.local_admin import _channel
    import sqlite3
    from contextlib import closing

    config, _ = library
    pdf(config.pdf_dir / "a.pdf", "Alpha")
    with running(config):
        pass
    with closing(sqlite3.connect(_channel(config), isolation_level=None)) as db:
        db.execute(
            "INSERT INTO slot VALUES('old','old','queued',?)",
            (json.dumps(dict(action="index", yes=True)),),
        )
    with running(config) as r:
        assert submit(config, dict(action="list"))["paper_count"] == 0
        assert r.store.count() == 0


def test_idle_worker_drops_large_response_and_exits(library):
    import threading
    import weakref
    import gc

    class Response(dict):
        pass

    refs = []

    def handler(request, channel):
        result = Response(payload="x" * 65536)
        refs.append(weakref.ref(result))
        return result

    config, _ = library
    with writer(config), admin_worker(config, handler):
        worker = next(t for t in threading.enumerate() if t.name == "rag-paper-admin")
        assert len(submit(config, dict(action="export"))["payload"]) == 65536
        gc.collect()
        assert refs[0]() is None
    assert not worker.is_alive()


def test_owned_connections_closed_on_error(library, monkeypatch):
    from unittest.mock import Mock
    from rag_paper.indexer import count_total_chunks, refresh_chunk_metadata, run_indexing
    from rag_paper.enrichment import provider_session

    config, _ = library
    pdf(config.pdf_dir / "a.pdf", "Alpha")
    client = Mock()
    monkeypatch.setattr("rag_paper.store.chromadb.PersistentClient", lambda **kw: client)
    collection = client.get_or_create_collection.return_value
    collection.get.side_effect = RuntimeError("read error")
    collection.count.side_effect = RuntimeError("count error")
    assert count_total_chunks(config) is None
    client.close.assert_called_once()
    with pytest.raises(RuntimeError, match="read error"):
        refresh_chunk_metadata(config)
    assert client.close.call_count == 2
    assert run_indexing(config).skipped_files == 1
    assert client.close.call_count == 3
    monkeypatch.setattr(
        "rag_paper.retrieval.Catalog", Mock(side_effect=ValueError("broken catalog"))
    )
    with pytest.raises(ValueError, match="broken catalog"):
        HybridRetriever(config)
    assert client.close.call_count == 4
    provider = Mock()
    monkeypatch.setattr(
        "rag_paper.enrichment._build_provider_clients", lambda cfg: {"crossref": provider}
    )
    monkeypatch.setattr(
        "rag_paper.enrichment.MetadataEnrichmentCache", Mock(side_effect=OSError("cache error"))
    )
    with pytest.raises(OSError, match="cache error"):
        with provider_session(config):
            pytest.fail("unreachable")
    provider.close.assert_called_once()


def test_mcp_redacts_local_paths_including_legacy_history(library):
    config, _ = library
    config.index_status_path.parent.mkdir(parents=True, exist_ok=True)
    config.index_status_path.write_text(
        json.dumps(
            [
                {"mode": {"file": str(config.pdf_dir / "a.pdf")}},
                {"mode": {"file_path": r"C:\example\papers\b.pdf"}},
            ]
        ),
        encoding="utf-8",
    )
    with running(config) as r:
        server = _server_for_retriever(config, r)
        info = asyncio.run(server.call_tool("service_info", {}))[1]
        assert info["paper_root_count"] == 1
        assert "paper_roots" not in info and "chroma_dir" not in info
        status = asyncio.run(server.call_tool("get_index_status", {"limit": 2}))[1]
        assert status["latest"]["mode"]["file"] == "a.pdf"
        assert status["history"][1]["mode"]["file_path"] == "b.pdf"
        assert str(config.pdf_dir) in config.index_status_path.read_text(encoding="utf-8").replace(
            "\\\\", "\\"
        )


def test_online_log_tail_and_per_import_enrichment_override(library, monkeypatch):
    from rag_paper.logging import server_logging

    config, _ = library
    config.metadata_enrichment.enabled = True

    def forbidden(*args, **kw):
        pytest.fail("unexpected DOI lookup")

    monkeypatch.setattr("rag_paper.enrichment.enrich_targets", forbidden)
    for n in range(7):
        pdf(config.pdf_dir / f"a{n}.pdf", f"Alpha {n}")
    events = []
    with server_logging(config), running(config):
        result = submit(
            config,
            dict(action="index", yes=True, live=True, options=dict(skip_enrichment=True)),
            progress=events.append,
        )
    assert result["indexed_files"] == 7
    assert config.metadata_enrichment.enabled
    lines = events[-1]["log_lines"]
    assert len(lines) == 5 and "a6.pdf" in lines[-1] and "a2.pdf" in lines[0]
    assert all(len(e["log_lines"]) <= 5 for e in events)
    records = Path(config.logging.server_path).read_text(encoding="utf-8")
    assert records.count("index.file_complete") == 7
    assert "index.completed" in records


def test_reparse_preserves_all_vectors_and_works_online(library, monkeypatch, tmp_path):
    config, cfg = library
    path = config.pdf_dir / "example.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((40, 40), "Published as a conference paper at ICLR 2026")
        page.insert_text((40, 90), "ALPHA NARRATIVE UNDER-\nSTANDING", fontsize=17)
        page.insert_text((40, 710), "arXiv:2401.01234v2 [cs.AI] 12 Feb 2025")
        doc.save(path)
    submit(config, dict(action="index", yes=True))
    runner = CliRunner()

    def command(action, *flags):
        result = runner.invoke(cli, ["library", action, "--config", str(cfg), *flags])
        assert result.exit_code == 0, result.output
        return json.loads(result.stdout)

    def forbidden(*args, **kwargs):
        pytest.fail("Reparse must not call embeddings")

    with running(config) as r:
        lib = r.library
        pid = lib.search()[0]["paper_id"]
        with lib.db(True) as db:
            lib.save(
                db,
                pid,
                dict(
                    title="ALPHA NARRATIVE UNDER-",
                    tags=["Keep"],
                    abstract="Alpha summary",
                    authors=["Editor"],
                ),
                "index",
                "old import",
            )
        assert lib.sync(pid)
        lib.lock(pid, ["arxiv_category"])
        revision = lib.get(pid)["revision"]

        def snapshot():
            payload = r.store.collection.get(include=["documents", "embeddings"])
            return {
                cid: (text, vec.tobytes())
                for cid, text, vec in zip(
                    payload["ids"], payload["documents"], payload["embeddings"]
                )
            }

        before = snapshot()
        assert len(before) == 2
        cached = r._get_bm25_corpus()
        monkeypatch.setattr(OllamaEmbeddingProvider, "iter_embeddings", forbidden)
        report = tmp_path / "quality.json"
        command("quality", "--output", str(report))
        counts = json.loads(report.read_text(encoding="utf8"))["counts"]
        assert counts["truncated_title"] == counts["missing_year"] == counts["missing_doi"] == 1
        assert r._get_bm25_corpus() is cached
        preview = command("reparse", "--paper-id", pid[:10])
        assert preview["counts"] == {"preview": 1}
        assert lib.get(pid)["revision"] == revision
        assert "year" in preview["papers"][0]["diff"]
        result = command("reparse", "--apply")
        assert result["counts"] == {"synced": 1}
        assert lib.history(pid)[0]["batch"] == result["batch"]
        assert snapshot() == before
        meta = lib.get(pid)["metadata"]
        assert meta["title"] == "ALPHA NARRATIVE UNDERSTANDING"
        assert meta["year"] == 2026 and meta["preprint_year"] == 2024
        assert (
            "arxiv_category" not in meta
            and meta["tags"] == ["Keep"]
            and meta["authors"] == ["Editor"]
        )
        corpus = r._get_bm25_corpus()
        assert corpus is not cached and corpus.ranking.lookup[("arxiv", "2401.01234")]
        assert all(m["title"] == meta["title"] for m in corpus.metadatas)
        assert command("reparse", "--apply")["counts"] == {"unchanged": 1}
    assert command("quality", "--limit", "1")["counts"] == {"missing_doi": 1}


def test_reparse_batch_skips_review_and_replaced_file(library, monkeypatch):
    config, cfg = library
    for i in range(3):
        pdf(config.pdf_dir / f"{i}.pdf", f"Alpha study {i}")
    submit(config, dict(action="index", yes=True))
    with running(config) as r:
        lib = r.library
        ids = sorted(p["paper_id"] for p in lib.search())
        for pid in ids:
            with lib.db(True) as db:
                lib.save(db, pid, {"year": 2020}, "index", "old")
            assert lib.sync(pid)
        pdf(config.pdf_dir / lib.get(ids[0])["files"][0], "Beta")
        lib.edit(ids[1], lib.get(ids[1])["revision"], {"year": 2022}, dry_run=False)

        def forbidden(*args, **kwargs):
            pytest.fail("Unexpected vector request")

        monkeypatch.setattr(OllamaEmbeddingProvider, "iter_embeddings", forbidden)
        assert (
            submit(config, dict(action="quality", options=dict(offset=1, limit=1)))["papers"][0][
                "paper_id"
            ]
            == ids[1]
        )
        result = submit(config, dict(action="reparse", options=dict(apply=True, fields="title")))
        assert result["counts"] == {"failed": 1, "skipped": 1, "synced": 1}
        assert "title" not in lib.get(ids[0])["metadata"]
        assert "title" not in lib.get(ids[1])["metadata"]
        assert lib.get(ids[2])["metadata"]["title"].startswith("Alpha")


def test_reparse_retry_after_restart_is_metadata_only(library, monkeypatch):
    config, _ = library
    pdf(config.pdf_dir / "example.pdf", "Alpha paper")
    submit(config, dict(action="index", yes=True))
    with running(config) as r:
        lib = r.library
        pid = lib.search()[0]["paper_id"]
        with lib.db(True) as db:
            lib.save(db, pid, {"title": "Alpha-", "abstract": "Alpha abstract"}, "index", "old")
        assert lib.sync(pid)

        def forbidden(*args, **kwargs):
            pytest.fail("Retry must preserve abstract vectors")

        monkeypatch.setattr(OllamaEmbeddingProvider, "iter_embeddings", forbidden)
        monkeypatch.setattr(lib, "project_metadata", lambda *args: 1 / 0)
        result = submit(config, dict(action="reparse", options=dict(apply=True)))
        assert result["counts"] == {"sync_pending": 1}
        assert submit(config, dict(action="quality"))["counts"]["sync_pending"] == 1
    assert submit(config, dict(action="retry")) == {pid: True}
    with running(config) as r:
        with r.library.db() as db:
            assert not db.execute("SELECT * FROM metadata_only_tasks").fetchall()
        assert len(r.store.collection.get()["ids"]) == 2
