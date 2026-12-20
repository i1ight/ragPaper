from __future__ import annotations

from pathlib import Path

import chromadb

from rag_paper.config import AppConfig
from rag_paper.indexer import refresh_chunk_metadata


def test_refresh_chunk_metadata_updates_without_reembedding(tmp_path: Path) -> None:
    config = AppConfig()
    config.chroma.persist_dir = str(tmp_path / "chroma")

    # Seed a collection with chunks carrying OLD metadata. Explicit (dummy)
    # embeddings avoid needing any embedding model.
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    coll = client.get_or_create_collection("papers", metadata={"hnsw:space": "cosine"})
    coll.add(
        ids=["c1", "c2"],
        embeddings=[[0.0] * 8, [0.0] * 8],
        documents=["body one", "body two"],
        metadatas=[
            {
                "source_path": "/papers/p.pdf",
                "file_name": "p.pdf",
                "title": "OLD TITLE",
                "doi": "10.1/old",
                "chunk_index": 0,
            },
            {
                "source_path": "/papers/p.pdf",
                "file_name": "p.pdf",
                "title": "OLD TITLE",
                "doi": "10.1/old",
                "chunk_index": 1,
            },
        ],
    )

    corrected = {
        "/papers/p.pdf": {
            "title": "NEW TITLE",
            "doi": "10.1/new",
            "authors": ["Alice", "Bob"],
            "year": 2024,
        }
    }
    summary = refresh_chunk_metadata(config, metadata_map=corrected)

    assert summary.papers == 1
    assert summary.chunks_updated == 2
    assert summary.skipped_papers == 0

    after = coll.get(include=["metadatas", "documents"])
    metas = after["metadatas"]
    # Corrected fields applied, lists flattened to Chroma primitives.
    assert all(m["title"] == "NEW TITLE" for m in metas)
    assert all(m["doi"] == "10.1/new" for m in metas)
    assert all(m["year"] == 2024 for m in metas)
    assert all(m["authors"] == "Alice, Bob" for m in metas)
    # Chunk-specific fields preserved, documents (text) untouched.
    assert [m["chunk_index"] for m in metas] == [0, 1]
    assert all(m["source_path"] == "/papers/p.pdf" for m in metas)
    assert after["documents"] == ["body one", "body two"]


def test_refresh_chunk_metadata_skips_papers_without_metadata(tmp_path: Path) -> None:
    config = AppConfig()
    config.chroma.persist_dir = str(tmp_path / "chroma")

    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    coll = client.get_or_create_collection("papers", metadata={"hnsw:space": "cosine"})
    coll.add(
        ids=["c1"],
        embeddings=[[0.0] * 8],
        documents=["body"],
        metadatas=[{"source_path": "/papers/unknown.pdf", "file_name": "unknown.pdf", "title": "OLD"}],
    )

    summary = refresh_chunk_metadata(config, metadata_map={})  # nothing for this paper

    assert summary.papers == 0
    assert summary.chunks_updated == 0
    assert summary.skipped_papers == 1
    # Untouched.
    assert coll.get(include=["metadatas"])["metadatas"][0]["title"] == "OLD"


def test_refresh_chunk_metadata_bumps_manifest_for_hot_reload(tmp_path: Path) -> None:
    config = AppConfig()
    config.chroma.persist_dir = str(tmp_path / "chroma")

    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    coll = client.get_or_create_collection("papers", metadata={"hnsw:space": "cosine"})
    coll.add(
        ids=["c1"],
        embeddings=[[0.0] * 8],
        documents=["body"],
        metadatas=[{"source_path": "/papers/p.pdf", "file_name": "p.pdf", "title": "OLD"}],
    )

    manifest = tmp_path / "chroma" / "index_manifest.json"
    assert not manifest.exists()  # nothing indexed yet

    refresh_chunk_metadata(config, metadata_map={"/papers/p.pdf": {"title": "NEW"}})

    # Metadata refresh must rewrite the manifest so its mtime signals a reload to
    # a long-lived MCP server (the refresh itself does not change chunk count).
    assert manifest.exists()
    assert coll.get(include=["metadatas"])["metadatas"][0]["title"] == "NEW"
