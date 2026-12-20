from __future__ import annotations

from rag_paper.inspection import (
    _matches_selector,
    _resolve_citations,
    _select_target,
    _summaries_from_payload,
)


def test_summaries_group_chunks_by_source_path() -> None:
    payload = {
        "ids": ["chunk-a", "chunk-b", "chunk-c"],
        "metadatas": [
            {
                "source_path": "/papers/a.pdf",
                "file_name": "a.pdf",
                "title": "Paper A",
                "year": 2024,
                "doi": "10.1000/a",
            },
            {
                "source_path": "/papers/a.pdf",
                "file_name": "a.pdf",
                "title": "Paper A",
                "year": 2024,
            },
            {
                "source_path": "/papers/b.pdf",
                "file_name": "b.pdf",
                "title": "Paper B",
            },
        ],
    }

    summaries = sorted(_summaries_from_payload(payload), key=lambda item: item.file_name)

    assert len(summaries) == 2
    assert summaries[0].file_name == "a.pdf"
    assert summaries[0].title == "Paper A"
    assert summaries[0].chunk_count == 2
    assert summaries[0].doi == "10.1000/a"
    assert summaries[1].file_name == "b.pdf"
    assert summaries[1].chunk_count == 1


def test_selector_matches_fuzzy_fields() -> None:
    assert _matches_selector("paper", "/papers/a.pdf", "a.pdf", "A Useful Paper", "10.1000/a")
    assert _matches_selector("1000/a", "/papers/a.pdf", "a.pdf", "A Useful Paper", "10.1000/a")
    assert _matches_selector("papers/a", "/papers/a.pdf", "a.pdf", "A Useful Paper", "10.1000/a")


def _citation_papers() -> dict:
    return {
        "/A.pdf": {
            "title": "Paper A",
            "file_name": "A.pdf",
            "doi": "10.1/a",
            "referenced_dois": ["10.1/b", "10.1/external"],
            "cited_by_count": 42,
        },
        "/B.pdf": {"title": "Paper B", "file_name": "B.pdf", "doi": "10.1/b", "year": 2023},
        "/C.pdf": {
            "title": "Paper C",
            "file_name": "C.pdf",
            "doi": "10.1/c",
            "year": 2024,
            "referenced_dois": ["10.1/a"],  # C cites A
        },
    }


def test_select_target_matches_title_or_doi() -> None:
    papers = _citation_papers()
    assert _select_target(papers, "paper a") == "/A.pdf"
    assert _select_target(papers, "10.1/b") == "/B.pdf"
    assert _select_target(papers, "nope") is None
    assert _select_target(papers, "") is None


def test_resolve_citations_local_and_external_and_incoming() -> None:
    papers = _citation_papers()
    out = _resolve_citations(papers, "/A.pdf", external_sample=10, incoming_limit=10)

    # Outgoing: 10.1/b is local (B), 10.1/external is not.
    assert {v["file_name"] for v in out["outgoing"]["local"]} == {"B.pdf"}
    assert out["outgoing"]["local_count"] == 1
    assert out["outgoing"]["external_count"] == 1
    assert out["outgoing"]["external_sample"] == ["doi:10.1/external"]

    # Incoming: C references A.
    assert {v["doi"] for v in out["incoming"]} == {"10.1/c"}
    assert out["incoming_count"] == 1

    # Paper context carries doi + cited_by_count.
    assert out["paper"]["doi"] == "10.1/a"
    assert out["paper"]["cited_by_count"] == 42

    # No filesystem paths leak to MCP clients.
    assert "source_path" not in out["paper"]
    for view in out["outgoing"]["local"] + out["incoming"]:
        assert "source_path" not in view


def test_resolve_citations_handles_paper_without_references() -> None:
    papers = {"/X.pdf": {"title": "X", "file_name": "X.pdf", "doi": "10.1/x"}}
    out = _resolve_citations(papers, "/X.pdf", external_sample=5, incoming_limit=5)
    assert out["outgoing"]["local"] == []
    assert out["outgoing"]["external_count"] == 0
    assert out["incoming"] == []


def test_inspection_releases_clients_on_success_and_failure(tmp_path, monkeypatch):
    from unittest.mock import Mock
    import pytest
    from rag_paper.config import AppConfig
    from rag_paper.inspection import inspect_indexed_papers, paper_citations

    client = Mock()
    monkeypatch.setattr("rag_paper.store.chromadb.PersistentClient", Mock(return_value=client))
    config = AppConfig(data_dir=str(tmp_path))
    collection = client.get_or_create_collection.return_value
    collection.get.return_value = {"ids": [], "metadatas": []}
    assert paper_citations(config, "unknown") is None
    client.close.assert_called_once()
    collection.get.side_effect = RuntimeError("read failed")
    with pytest.raises(RuntimeError):
        inspect_indexed_papers(config)
    assert client.close.call_count == 2
