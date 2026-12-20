from __future__ import annotations

import os
from typing import Any

from rag_paper.config import AppConfig
from rag_paper.models import SearchResult
from rag_paper.retrieval import (
    BM25Corpus,
    HybridRetriever,
    _group_by_paper,
    result_to_dict,
    tokenize,
)


def _result(chunk_id: str, score: float, source: str | None = None) -> SearchResult:
    metadata = {"source_path": source} if source else {}
    return SearchResult(chunk_id=chunk_id, text=f"text-{chunk_id}", metadata=metadata, score=score)


def _sr(
    chunk_id: str,
    *,
    vector_score: float | None = None,
    bm25_score: float | None = None,
) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        text=f"t-{chunk_id}",
        metadata={},
        score=0.0,
        vector_score=vector_score,
        bm25_score=bm25_score,
    )


def test_tokenize_keeps_ascii_words() -> None:
    assert tokenize("BM25 hybrid search") == ["bm25", "hybrid", "search"]


def test_tokenize_splits_cjk_into_characters() -> None:
    tokens = tokenize("注意力机制 attention")
    # CJK characters become individual tokens, not one giant token.
    assert {"注", "意", "力", "机", "制"} <= set(tokens)
    assert "attention" in tokens
    assert "注意力机制" not in tokens


class _FakeStore:
    """Stand-in for ChromaPaperStore: records calls so caching is observable."""

    def __init__(self, chunks: list[tuple[str, str, dict[str, Any]]]) -> None:
        self._chunks = chunks
        self.list_calls = 0
        self.count_calls = 0
        self.reload_calls = 0

    def reload(self) -> None:
        self.reload_calls += 1

    def count(self) -> int:
        self.count_calls += 1
        return len(self._chunks)

    def list_chunks(self, where: dict[str, Any] | None = None, **_: Any) -> dict[str, Any]:
        self.list_calls += 1
        return {
            "ids": [c[0] for c in self._chunks],
            "documents": [c[1] for c in self._chunks],
            "metadatas": [c[2] for c in self._chunks],
        }

    def get_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        for cid, document, metadata in self._chunks:
            if cid == chunk_id:
                return {"id": cid, "text": document, "metadata": metadata}
        return None


def test_bm25_corpus_ranks_chinese_query_against_chinese_doc() -> None:
    # With char-level tokenization a Chinese query matches the Chinese doc; under
    # the old whole-run tokenization it would match nothing. Three docs so the
    # term's IDF is positive (a term in 1 of 2 docs has IDF ~0 in BM25).
    corpus = BM25Corpus(
        ids=["a", "b", "c"],
        documents=[
            "注意力机制是深度学习的核心组件 attention is all you need",
            "this paper studies graph neural networks",
            "reinforcement learning for robotics control",
        ],
        metadatas=[{}, {}, {}],
    )
    results = corpus.score("注意力", top_k=3)

    assert list(results.keys())[0] == "a"
    assert results["a"].bm25_score > 0.0


def test_bm25_corpus_applies_metadata_filter_post_score() -> None:
    corpus = BM25Corpus(
        ids=["c1", "c2"],
        documents=["transformer attention model", "convolutional networks attention"],
        metadatas=[{"year": 2023}, {"year": 2021}],
    )
    results = corpus.score("attention", top_k=5, year=2023)
    assert set(results) == {"c1"}


def _retriever_with_fake_store(
    tmp_path, chunks: list[tuple[str, str, dict[str, Any]]]
) -> HybridRetriever:
    config = AppConfig()
    config.chroma.persist_dir = str(tmp_path / "chroma")
    retriever = HybridRetriever(config)
    retriever.store = _FakeStore(chunks)
    return retriever


def test_bm25_corpus_is_cached_when_count_unchanged(tmp_path) -> None:
    retriever = _retriever_with_fake_store(
        tmp_path,
        [("c1", "alpha beta", {}), ("c2", "gamma delta", {})],
    )
    first = retriever._get_bm25_corpus()
    second = retriever._get_bm25_corpus()

    assert first is second  # reused, not rebuilt
    assert retriever.store.list_calls == 1  # built exactly once
    assert retriever.store.count_calls == 2  # validated on each call


def test_bm25_corpus_rebuilds_when_count_changes(tmp_path) -> None:
    retriever = _retriever_with_fake_store(
        tmp_path,
        [("c1", "alpha beta", {}), ("c2", "gamma delta", {})],
    )
    first = retriever._get_bm25_corpus()

    # Simulate new papers being indexed: chunk count grows.
    retriever.store = _FakeStore(
        [("c1", "alpha beta", {}), ("c2", "gamma delta", {}), ("c3", "epsilon zeta", {})]
    )
    second = retriever._get_bm25_corpus()

    assert first is not second  # rebuilt because count changed
    assert retriever.store.list_calls == 1  # new store built once


def _retriever_with_manifest(
    tmp_path, chunks: list[tuple[str, str, dict[str, Any]]], mtime_ns: int
) -> HybridRetriever:
    """Build a retriever whose manifest exists with a pinned mtime, so reload
    behavior is deterministic regardless of filesystem mtime granularity."""
    manifest = tmp_path / "chroma" / "index_manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text('{"files": {}}\n')
    os.utime(manifest, ns=(mtime_ns, mtime_ns))
    retriever = _retriever_with_fake_store(tmp_path, chunks)
    return retriever


def test_refresh_if_stale_no_reload_when_manifest_unchanged(tmp_path) -> None:
    retriever = _retriever_with_manifest(tmp_path, [], mtime_ns=1_000_000_000)

    retriever._refresh_if_stale()
    assert retriever.store.reload_calls == 0


def test_refresh_if_stale_reloads_when_manifest_changes(tmp_path) -> None:
    retriever = _retriever_with_manifest(tmp_path, [], mtime_ns=1_000_000_000)
    # Prime the BM25 cache so we can assert it is dropped on reload.
    retriever._get_bm25_corpus()
    assert retriever._bm25_corpus is not None

    # Simulate the CLI rewriting the manifest (e.g. after `rag-paper index`).
    os.utime(retriever._manifest_path, ns=(2_000_000_000, 2_000_000_000))
    retriever._refresh_if_stale()

    assert retriever.store.reload_calls == 1
    assert retriever._bm25_corpus is None  # cache invalidated -> rebuilt lazily


def test_search_by_metadata_triggers_refresh_if_stale(tmp_path) -> None:
    retriever = _retriever_with_manifest(tmp_path, [], mtime_ns=1_000_000_000)

    os.utime(retriever._manifest_path, ns=(2_000_000_000, 2_000_000_000))
    # search_by_metadata() must call _refresh_if_stale() before reading the store.
    retriever.search_by_metadata(limit=10)

    assert retriever.store.reload_calls == 1


def test_bm25_search_uses_cache_and_applies_filters(tmp_path) -> None:
    retriever = _retriever_with_fake_store(
        tmp_path,
        [
            ("c1", "transformer attention model", {"year": 2023}),
            ("c2", "convolutional neural networks", {"year": 2021}),
        ],
    )
    results = retriever._bm25_search("attention", author=None, tag=None, year=2023, file_name=None)
    assert "c1" in results and "c2" not in results

    # A second call must reuse the cached corpus (no rebuild).
    retriever._bm25_search("networks", author=None, tag=None, year=None, file_name=None)
    assert retriever.store.list_calls == 1


def test_group_by_paper_keeps_best_chunk_per_paper() -> None:
    ranked = [
        _result("a1", 0.9, "/paperA.pdf"),
        _result("a2", 0.7, "/paperA.pdf"),
        _result("b1", 0.8, "/paperB.pdf"),
    ]
    grouped = _group_by_paper(ranked, top_k=10)

    assert [g.chunk_id for g in grouped] == ["a1", "b1"]  # best per paper, score order
    a = next(g for g in grouped if g.chunk_id == "a1")
    assert a.chunk_count == 2
    assert a.other_chunk_ids == ["a2"]
    b = next(g for g in grouped if g.chunk_id == "b1")
    assert b.chunk_count == 1
    assert b.other_chunk_ids == []


def test_group_by_paper_folds_same_doi_different_paths() -> None:
    # The same paper indexed from two roots shares a DOI and must fold into one
    # result instead of appearing twice.
    ranked = [
        SearchResult(
            chunk_id="a1",
            text="t",
            score=0.9,
            metadata={"source_path": "/PublicPapers/seed.pdf", "doi": "10.1/seed"},
        ),
        SearchResult(
            chunk_id="b1",
            text="t",
            score=0.8,
            metadata={"source_path": "/Zotero/seed.pdf", "doi": "10.1/seed"},
        ),
        SearchResult(
            chunk_id="c1",
            text="t",
            score=0.7,
            metadata={"source_path": "/PublicPapers/other.pdf", "doi": "10.1/other"},
        ),
    ]
    grouped = _group_by_paper(ranked, top_k=10)

    assert [g.chunk_id for g in grouped] == ["a1", "c1"]  # a1 and b1 folded by DOI
    seed = next(g for g in grouped if g.chunk_id == "a1")
    assert seed.chunk_count == 2
    assert seed.other_chunk_ids == ["b1"]


def test_group_by_paper_respects_top_k() -> None:
    ranked = [
        _result("a1", 0.9, "/A"),
        _result("b1", 0.8, "/B"),
        _result("c1", 0.7, "/C"),
    ]
    grouped = _group_by_paper(ranked, top_k=2)
    assert [g.chunk_id for g in grouped] == ["a1", "b1"]


def test_group_by_paper_falls_back_to_chunk_id_without_source_path() -> None:
    ranked = [_result("x1", 0.9), _result("x2", 0.5)]  # no source_path
    grouped = _group_by_paper(ranked, top_k=10)
    assert len(grouped) == 2  # each treated as its own paper


def test_result_to_dict_truncates_text() -> None:
    result = SearchResult(chunk_id="c1", text="x" * 500, metadata={}, score=0.5)
    payload = result_to_dict(result, max_text_chars=100)
    assert len(payload["text"]) < 500
    assert payload["text"].endswith(" …")


def test_result_to_dict_omits_group_fields_unless_set() -> None:
    plain = SearchResult(chunk_id="c1", text="hi", metadata={}, score=0.5)
    payload = result_to_dict(plain)
    assert "chunk_count" not in payload
    assert "other_chunk_ids" not in payload

    grouped = SearchResult(
        chunk_id="c1", text="hi", metadata={}, score=0.5, chunk_count=3, other_chunk_ids=["c2"]
    )
    payload = result_to_dict(grouped)
    assert payload["chunk_count"] == 3
    assert payload["other_chunk_ids"] == ["c2"]


def test_result_to_dict_strips_source_path() -> None:
    result = SearchResult(
        chunk_id="c1",
        text="hi",
        metadata={"doi": "10.1/x", "source_path": "/secret/p.pdf", "file_name": "p.pdf"},
        score=0.5,
    )
    payload = result_to_dict(result)
    assert "source_path" not in payload["metadata"]
    assert payload["metadata"]["doi"] == "10.1/x"


def test_export_context_omits_path_shows_doi(tmp_path) -> None:
    retriever = _retriever_with_fake_store(
        tmp_path,
        [
            (
                "c1",
                "body text here",
                {"title": "My Paper", "doi": "10.1/x", "source_path": "/secret/zotero/p.pdf"},
            ),
        ],
    )
    out = retriever.export_context(["c1"])
    assert "My Paper" in out
    assert "doi: 10.1/x" in out
    assert "body text here" in out
    assert "/secret" not in out
    assert "zotero" not in out


def test_merge_rrf_favors_item_present_in_both_lists(tmp_path) -> None:
    retriever = _retriever_with_fake_store(tmp_path, [])
    retriever.config.retrieval.fusion = "rrf"
    retriever.config.retrieval.rrf_k = 60

    # vector ranked: a(1), b(2); bm25 ranked: b(1), c(2). b is in both -> top.
    merged = retriever._merge(
        {"a": _sr("a", vector_score=0.9), "b": _sr("b", vector_score=0.5)},
        {"b": _sr("b", bm25_score=1.0), "c": _sr("c", bm25_score=0.8)},
    )
    ordered = sorted(merged.values(), key=lambda r: r.score, reverse=True)

    assert [r.chunk_id for r in ordered] == ["b", "a", "c"]
    assert ordered[0].score > ordered[1].score > ordered[2].score
    # vector/bm25 sub-scores are preserved for transparency
    assert merged["b"].vector_score == 0.5
    assert merged["b"].bm25_score == 1.0
    assert merged["a"].bm25_score == 0.0  # bm25-only-missing -> 0


def test_merge_linear_uses_weights(tmp_path) -> None:
    retriever = _retriever_with_fake_store(tmp_path, [])
    retriever.config.retrieval.fusion = "linear"  # weights default 0.65 / 0.35

    merged = retriever._merge(
        {"a": _sr("a", vector_score=1.0)},
        {"a": _sr("a", bm25_score=1.0)},
    )
    assert abs(merged["a"].score - 1.0) < 1e-9  # 0.65*1.0 + 0.35*1.0


def test_search_by_metadata_group_by_paper_picks_earliest_per_paper(tmp_path) -> None:
    chunks = [
        ("a1", "body a1", {"source_path": "/A.pdf", "chunk_index": 1, "year": 2024}),
        ("a0", "intro a0", {"source_path": "/A.pdf", "chunk_index": 0, "year": 2024}),
        ("a_abs", "abstract", {"source_path": "/A.pdf", "chunk_type": "abstract", "year": 2024}),
        ("b0", "intro b0", {"source_path": "/B.pdf", "chunk_index": 0, "year": 2024}),
    ]
    retriever = _retriever_with_fake_store(tmp_path, chunks)
    results = retriever.search_by_metadata(year=2024, limit=10, group_by_paper=True)

    assert [r.chunk_id for r in results] == ["a0", "b0"]  # one per paper, earliest chunk
    a = next(r for r in results if r.chunk_id == "a0")
    assert a.chunk_count == 3  # a0, a1, a_abs all belong to /A.pdf
    assert set(a.other_chunk_ids) == {"a1", "a_abs"}


def test_search_by_metadata_without_grouping_returns_chunks(tmp_path) -> None:
    chunks = [
        ("a0", "t", {"source_path": "/A.pdf", "chunk_index": 0, "year": 2024}),
        ("a1", "t", {"source_path": "/A.pdf", "chunk_index": 1, "year": 2024}),
    ]
    retriever = _retriever_with_fake_store(tmp_path, chunks)
    results = retriever.search_by_metadata(year=2024, limit=10)

    assert {r.chunk_id for r in results} == {"a0", "a1"}
    assert all(r.chunk_count is None for r in results)  # not grouped


def test_parallel_cold_search_builds_one_corpus(tmp_path):
    import time
    from concurrent.futures import ThreadPoolExecutor

    retriever = _retriever_with_fake_store(tmp_path, [("1", "one document", {})])
    original = retriever.store.list_chunks

    def slow_load():
        time.sleep(0.03)
        return original()

    retriever.store.list_chunks = slow_load
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda _: retriever._get_bm25_corpus(), range(6)))
    assert len({id(c) for c in results}) == 1
    assert retriever.store.list_calls == 1


def test_retriever_reload_and_shutdown(tmp_path, monkeypatch):
    from unittest.mock import Mock

    clients = [Mock(), Mock()]
    monkeypatch.setattr("rag_paper.store.chromadb.PersistentClient", Mock(side_effect=clients))
    retriever = HybridRetriever(AppConfig(data_dir=str(tmp_path)))
    retriever.store.reload()
    clients[0].close.assert_called_once()
    clients[1].close.assert_not_called()
    retriever.close()
    clients[1].close.assert_called_once()
    assert retriever._reranker.client.is_closed
