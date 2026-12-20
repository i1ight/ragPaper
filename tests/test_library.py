import asyncio
import base64
import hashlib
import shutil
from pathlib import Path

import pymupdf
import pytest

from rag_paper.catalog import Catalog
from rag_paper.config import AppConfig
from rag_paper.indexer import run_indexing
from rag_paper.mcp_server import create_mcp_server
from rag_paper.reading import pdf_part, read, outline, pages
from rag_paper.retrieval import HybridRetriever, metadata_matches, _paper_group_key


class Offline:
    def embed_texts(self, texts):
        return [[1.0, 2.0, 3.0, 4.0] for _ in texts]

    def embed_query(self, text):
        return self.embed_texts([text])[0]


@pytest.fixture
def env(tmp_path, monkeypatch):
    root = tmp_path / "papers"
    root.mkdir()
    config = AppConfig.model_validate(
        dict(
            data_dir=str(tmp_path / "data"),
            papers=[dict(root_path=str(root), skip_marker_file=".skip")],
            metadata_enrichment={"enabled": False},
            reranker={"enabled": False},
            dedup={"enabled": False},
        )
    )
    for module in ("indexer", "retrieval", "embeddings"):
        monkeypatch.setattr(
            f"rag_paper.{module}.build_embedding_provider", lambda config: Offline()
        )
    return root, config


def create(path, title="Catalog Integration Testing"):
    with pymupdf.open() as d:
        page = d.new_page()
        page.insert_text((40, 60), title, fontsize=19)
        page.insert_text(
            (40, 120), "Abstract\nTesting paper management\nIntroduction\nMore content."
        )
        d.save(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def indexed(env):
    root, config = env
    path = root / "one.pdf"
    pid = create(path)
    assert run_indexing(config).indexed_files == 1
    lib = Catalog(config, HybridRetriever(config).store)
    return lib, pid, path


def test_edits_review_clear_and_retry(env, monkeypatch):
    lib, pid, path = indexed(env)
    assert lib.get(pid[:8])["revision"] == 1
    assert lib.edit(pid, 1, {"year": 2020})["status"] == "preview"
    with pytest.raises(ValueError):
        lib.edit(pid, 1, {"source_path": "elsewhere"})
    result = lib.edit(
        pid,
        1,
        {"doi": "https://doi.org/10.1234/TEST", "year": 2020, "abstract": "Data"},
        reason="verified",
        dry_run=False,
    )
    assert result["status"] == "synced"
    assert len(lib.store.collection.get()["ids"]) == 2
    with pytest.raises(ValueError):
        lib.edit(pid, 1, {"year": 2021})
    rid = lib.edit(pid, 2, clear=["doi"], dry_run=False)["review_id"]
    assert lib.get(pid)["metadata"]["doi"] == "10.1234/test"
    assert lib.decide(rid, True)["status"] == "synced"
    metas = lib.store.collection.get()["metadatas"]
    assert len(metas) == 1 and "doi" not in metas[0] and "abstract" not in metas[0]
    with monkeypatch.context() as m:
        m.setattr(lib, "project", lambda *a: 1 / 0)
        assert (
            lib.edit(pid, 3, add_tags=["AI", "ai", "topic/sub"], dry_run=False)["status"]
            == "sync_pending"
        )
    assert lib.retry() == {pid: True}
    assert lib.search(all_tags=["topic"], children=True)
    assert not lib.search(any_tags=["AI"], exclude=["topic/sub"])
    assert lib.rename("AI", "Artificial Intelligence", False)["affected"] == 1
    assert lib.search(all_tags=["ai"])
    assert not metadata_matches({"tags": "Explainability"}, tag="AI")
    lib.lock(pid, ["tags"])
    with pytest.raises(ValueError):
        lib.edit(pid, 5, add_tags=["B"])
    lib.lock(pid, [])
    lib.edit(pid, 5, add_tags=["B"], dry_run=False)
    assert lib.edit(pid, 6, undo=lib.history(pid)[0]["id"], dry_run=False)["status"] == "synced"
    assert not lib.search(all_tags=["B"])
    assert run_indexing(lib.config, force=True).indexed_files == 1
    assert lib.get(pid)["metadata"]["year"] == 2020
    assert not lib.audit()["inconsistent_chunks"]


def test_copies_permissions_and_rollback(env, monkeypatch):
    lib, pid, path = indexed(env)
    other = path.with_name("copy.pdf")
    shutil.copyfile(path, other)
    assert run_indexing(lib.config).indexed_files == 1
    assert len(lib.search()) == 1 and len(lib.get(pid)["files"]) == 2
    assert lib.audit()["copies"][0]["copies"] == 2
    path.unlink()
    assert base64.b64decode(pdf_part(lib, pid)["data_base64"]) == other.read_bytes()
    marker = other.parent / ".skip"
    marker.touch()
    with pytest.raises(ValueError):
        pdf_part(lib, pid)
    marker.unlink()
    old = lib.store.collection.get()["ids"]
    create(other, "Entirely changed original")
    with pytest.raises(ValueError):
        pdf_part(lib, pid)
    monkeypatch.setattr(Offline, "embed_texts", lambda *args: 1 / 0)
    assert run_indexing(lib.config, force=True).indexed_files == 0
    assert lib.store.collection.get()["ids"] == old


def test_conflict_graph(env):
    lib, pid, path = indexed(env)
    second = create(path.with_name("two.pdf"), "Second article title")
    run_indexing(lib.config)
    lib.edit(pid, 1, {"doi": "10.1234/example"}, reason="verified", dry_run=False)
    result = lib.edit(second, 1, {"doi": "10.1234/example"}, reason="verified", dry_run=False)
    assert result["status"] == "pending_review"
    lib.decide(result["review_id"], False)
    lib.edit(second, 1, {"referenced_dois": ["10.1234/example"]}, dry_run=False)
    assert lib.graph(pid)["edges"] == [(second, pid)]
    assert _paper_group_key({"paper_id": pid, "doi": "bad"}, "x") != _paper_group_key(
        {"paper_id": second, "doi": "bad"}, "y"
    )
    with lib.db(True) as db:
        db.execute(
            "INSERT INTO papers(id,revision,metadata) VALUES(?,1,'{}')", (pid[:8] + "a" * 56,)
        )
    with pytest.raises(ValueError, match="Ambiguous"):
        lib.get(pid[:8])


def test_mcp(env):
    lib, pid, path = indexed(env)
    mcp = create_mcp_server(lib.config)

    async def exercise():
        result = await mcp.call_tool("get_paper_pdf", {"paper_id": pid})
        assert base64.b64decode(result[1]["data_base64"]) == path.read_bytes()
        res = list(await mcp.read_resource("paper://pdf/" + pid))
        assert res[0].content == path.read_bytes()
        await mcp.call_tool(
            "update_paper_metadata",
            dict(paper_id=pid, expected_revision=1, add_tags=["Test"], dry_run=False),
        )
        assert lib.search(all_tags=["test"])
        hits = await mcp.call_tool("search_by_metadata", {"tag": "test"})
        assert hits[1]["result"][0]["metadata"]["paper_id"] == pid

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "name,title",
    [
        ("1512.03385", "Deep Residual Learning for Image Recognition"),
        ("1706.03762", "Attention Is All You Need"),
        ("1810.04805", "BERT: Pre-training of Deep Bidirectional Transformers"),
        ("2010.11929", "An Image is Worth 16x16 Words"),
    ],
)
def test_local_samples(env, name, title):
    root, config = env
    sample = Path(__file__).resolve().parents[1] / "docs" / "classics" / (name + ".pdf")
    if not sample.exists():
        pytest.skip("Optional local PDF fixture")
    path = root / sample.name
    shutil.copyfile(sample, path)
    pid = hashlib.sha256(path.read_bytes()).hexdigest()
    assert run_indexing(config).indexed_files == 1
    retriever = HybridRetriever(config)
    lib = Catalog(config, retriever.store)
    paper = lib.get(pid[:12])
    assert paper["metadata"]["title"].casefold().startswith(title.casefold())
    assert outline(pages(lib, pid))
    assert "[Page 1]" in read(lib, pid, 1, 1)["text"]
    assert lib.edit(pid, 1, add_tags=["Regression"], dry_run=False)["status"] == "synced"
    assert (
        retriever.search(title, tag="Regression", group_by_paper=True)[0].metadata["paper_id"]
        == pid
    )
    assert run_indexing(config).indexed_files == 0
    buf = bytearray()
    offset = 0
    while offset is not None:
        part = pdf_part(lib, pid, offset, 1048576)
        buf.extend(base64.b64decode(part["data_base64"]))
        offset = part["next_offset"]
    assert buf == sample.read_bytes()


def test_migrate_cli_and_stale_json(env, monkeypatch):
    from click.testing import CliRunner
    import json
    from rag_paper.cli import cli
    from rag_paper.indexer import refresh_chunk_metadata
    from rag_paper.manifest import IndexManifest
    from rag_paper.metadata import save_paper_metadata

    root, config = env
    path = root / "old.pdf"
    pid = create(path)
    retriever = HybridRetriever(config)
    manifest = IndexManifest(config.chroma_dir / "index_manifest.json")
    manifest.update(path, pid, ["old"])
    manifest.save()
    retriever.store.collection.add(
        ids=["old"],
        documents=["Existing body"],
        embeddings=[[1.0, 2.0, 3.0, 4.0]],
        metadatas=[
            dict(
                source_path=str(path),
                title="Old paper title",
                file_name=path.name,
                doi="10.2222/old",
                chunk_index=0,
            )
        ],
    )
    save_paper_metadata(
        config.metadata_path, {str(path): {"doi": "10.2222/old", "authors": ["Alice", "Bob"]}}
    )
    config_file = root / "config.json"
    config_file.write_text(config.model_dump_json(by_alias=True))

    def command(*args):
        out = CliRunner().invoke(cli, ["library", *args, "--config", str(config_file)])
        assert out.exit_code == 0, (out.output, out.exception)
        return json.loads(out.output)

    monkeypatch.setattr(Offline, "embed_texts", lambda *args: 1 / 0)
    assert command("migrate")["eligible"] == 1
    assert not retriever.library.search()
    assert command("migrate", "--apply")["pending"] == []
    lib = retriever.library
    assert lib.get(pid)["metadata"]["authors"] == ["Alice", "Bob"]
    assert lib.search(missing=["year"])
    lib.edit(pid, 1, clear=["doi"], dry_run=False)
    rid = command("reviews")[0]["id"]
    assert command("approve", "--review-id", str(rid))["status"] == "synced"
    assert refresh_chunk_metadata(config).papers == 1
    command("migrate", "--apply")
    assert "doi" not in lib.get(pid)["metadata"]
    assert "doi" not in retriever.get_chunk("old")["metadata"]
    path.write_bytes(b"changed")
    assert command("migrate")["skipped"] == [path.name]


def test_mcp_batch_and_permissions(env):
    lib, pid, path = indexed(env)
    server = create_mcp_server(lib.config)

    async def exercise():
        result = await server.call_tool(
            "batch_update_metadata",
            dict(
                edits=[
                    dict(
                        paper_id=pid, expected_revision=1, updates={"year": 2020}, add_tags=["AI"]
                    ),
                    dict(paper_id=pid, expected_revision=1, updates={"title": "Outdated title"}),
                ],
                dry_run=False,
            ),
        )
        assert result[1]["results"][0]["status"] == "synced"
        assert "error" in result[1]["results"][1]
        result = await server.call_tool("compare_papers", dict(paper_ids=[pid], section="Abstract"))
        assert "Testing paper management" in result[1][pid]["text"]
        assert "More content" not in result[1][pid]["text"]
        lib.config.mcp.allow_edits = False
        lib.config.mcp.allow_pdf = False
        server2 = create_mcp_server(lib.config)
        tools = {t.name for t in await server2.list_tools()}
        assert not {"update_paper_metadata", "get_paper_pdf", "merge_tags"} & tools
        assert not await server2.list_resource_templates()

    asyncio.run(exercise())


def test_acl_headers_and_conflicting_volume(env):
    from rag_paper.title_quality import pick_title_line

    lib, pid, path = indexed(env)
    for title in ["GRAPHIA: Harnessing Social Graph Data", "DORA: A Dual-Objective Reinforcement"]:
        assert (
            pick_title_line(
                [
                    "Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics",
                    "July 2-7, 2026 ©2026 Association for Computational Linguistics",
                    title,
                ]
            )
            == title
        )
    result = lib.edit(pid, 1, {"doi": "10.18653/v1/2026.acl-long"}, reason="page 1", dry_run=False)
    assert result["status"] == "pending_review"


def test_aliases_and_cache_refresh(env):
    lib, pid, path = indexed(env)
    r = HybridRetriever(lib.config)
    assert not r.search("testing", tag="vision")
    lib.edit(pid, 1, add_tags=["Vision"], dry_run=False)
    assert r.search("testing", tag="vision")
    lib.rename("Vision", "Research/CV", False)
    assert r.search("testing", tag="vision")
    assert r.search_by_metadata(tag="research/cv")
    lib.edit(pid, 3, remove_tags=["vision"], dry_run=False)
    assert not r.search("testing", tag="vision")


def test_sample_corpus_bm25_and_catalog(env):
    root, config = env
    samples = Path(__file__).resolve().parents[1] / "docs" / "classics"
    queries = {
        "1512.03385": "residual learning degradation problem",
        "1706.03762": "scaled dot-product attention",
        "1810.04805": "masked language model next sentence prediction",
        "2010.11929": "ViT patch embeddings",
    }
    for stem in queries:
        path = samples / (stem + ".pdf")
        if not path.exists():
            pytest.skip("Optional local PDF fixture")
        shutil.copyfile(path, root / path.name)
    summary = run_indexing(config)
    assert summary.indexed_files == 4
    retriever = HybridRetriever(config)
    lib = retriever.library
    assert len(lib.search()) == 4
    assert not lib.audit()["pending"]
    corpus = retriever._get_bm25_corpus()
    for stem, query in queries.items():
        hits = corpus.score(query, top_k=5)
        first = next(iter(hits.values()))
        assert first.metadata["file_name"] == stem + ".pdf"
        assert lib.get(first.metadata["paper_id"][:8])["files"] == [stem + ".pdf"]
    print(f"Sample corpus: {summary.chunks} chunks, {len(queries)} first-hit checks passed.")


def test_repair_projection_and_identity_after_move(env):
    lib, pid, path = indexed(env)
    lib.edit(pid, 1, add_tags=["moved"], dry_run=False)
    store = lib.store.collection
    ids = store.get()["ids"]
    store.update(ids=ids, metadatas=[{"doi": "10.5555/stale"} for _ in ids])
    assert lib.audit()["inconsistent_chunks"] == len(ids)
    assert lib.repair(pid)["synced"]
    assert lib.audit()["inconsistent_chunks"] == 0
    new = path.rename(path.with_name("renamed.pdf"))
    run_indexing(lib.config)
    assert lib.search(all_tags=["moved"])[0]["paper_id"] == pid
    assert pdf_part(lib, pid)["file_name"] == new.name


def test_progress_counts_failures_and_only_planned_files(env):
    root, config = env
    create(root / "first.pdf")
    run_indexing(config)
    create(root / "second.pdf")
    (root / "broken.pdf").write_bytes(b"bad")
    events = []
    result = run_indexing(config, on_progress=events.append)
    assert result.indexed_files == 1 and result.skipped_files == 2
    assert {e.total for e in events} == {2}
    assert events[-1].processed == 2
    assert all(e.file_name != "first.pdf" for e in events)
    assert any(e.stage == "Failed" for e in events)
    assert any(e.stage == "Saving" and e.chunks == e.embedded > 0 for e in events)
    events.clear()
    run_indexing(config, file_path=str(root / "first.pdf"), on_progress=events.append)
    assert not events


def test_deferred_metadata_progress(env, monkeypatch):
    from rag_paper.metadata import save_paper_metadata

    root, config = env
    path = root / "demo.pdf"
    create(path)
    save_paper_metadata(config.metadata_path, {str(path): {"doi": "10.1234/demo"}})
    config.metadata_enrichment.enabled = True
    config.metadata_enrichment.timing = "after_index"
    monkeypatch.setattr("rag_paper.enrichment._build_provider_clients", lambda config: {})
    events = []
    run_indexing(config, on_progress=events.append)
    for stage in ("Metadata", "Syncing"):
        assert [e.processed for e in events if e.stage == stage] == [0, 1]
