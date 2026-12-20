from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection

from rag_paper.embeddings import EmbeddingProvider
from rag_paper.models import PaperChunk


def normalize_metadata(metadata: dict[str, Any]) -> dict[str, str | int | float | bool]:
    normalized: dict[str, str | int | float | bool] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            normalized[key] = value
        elif isinstance(value, list):
            normalized[key] = ", ".join(str(item) for item in value)
        else:
            normalized[key] = str(value)
    return normalized


def close_chroma_client(client) -> None:
    # Older Chroma versions have no explicit client lifecycle.
    close = getattr(client, "close", None)
    if close is not None:
        close()


def open_chroma_collection(path: Path, name: str):
    client = chromadb.PersistentClient(path=str(path))
    try:
        collection: Collection = client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )
    except Exception:
        close_chroma_client(client)
        raise
    return client, collection


class ChromaPaperStore:
    def __init__(
        self, persist_dir: Path, collection_name: str, embeddings: EmbeddingProvider
    ) -> None:
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.embeddings = embeddings
        persist_dir.mkdir(parents=True, exist_ok=True)
        self._open()

    def _open(self) -> None:
        client, collection = open_chroma_collection(self.persist_dir, self.collection_name)
        previous = getattr(self, "client", None)
        self.client, self.collection = client, collection
        if previous is not client:
            close_chroma_client(previous)

    def close(self) -> None:
        close_chroma_client(self.client)

    def reload(self) -> None:
        """Re-open the Chroma client and collection in place.

        A long-lived process (e.g. the stdio MCP server) caches collection data in
        its PersistentClient, so writes from another process (the CLI indexer) are
        not otherwise visible. Re-opening forces the next read to load current
        on-disk state. The embedding provider is reused, so this is cheap.
        """
        self._open()

    def upsert_chunks(self, chunks: list[PaperChunk], batch_size: int = 32) -> None:
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            vectors = self.embeddings.embed_texts([chunk.text for chunk in batch])
            self.collection.upsert(
                ids=[chunk.id for chunk in batch],
                documents=[chunk.text for chunk in batch],
                metadatas=[normalize_metadata(chunk.metadata) for chunk in batch],
                embeddings=vectors,
            )

    def replace_body(
        self,
        chunks: list[PaperChunk],
        previous: list[str],
        *,
        on_embedded: Callable[[int], None] | None = None,
    ) -> None:
        """Finish all embedding batches before publishing. Restore earlier rows on failure."""
        vectors = []
        # Streaming providers can report individual vectors. Other providers finish a batch at once.
        embed = (
            getattr(self.embeddings, "iter_embeddings", self.embeddings.embed_texts)
            if on_embedded
            else self.embeddings.embed_texts
        )
        for start in range(0, len(chunks), 32):
            for vector in embed([c.text for c in chunks[start : start + 32]]):
                vectors.append(vector)
                if on_embedded:
                    on_embedded(len(vectors))
        if len(vectors) != len(chunks) or not vectors:
            raise ValueError("Incomplete embedding batch")
        ids = [c.id for c in chunks]
        snapshot = self.collection.get(
            ids=list(set(ids + previous)), include=["embeddings", "metadatas", "documents"]
        )
        try:
            self.collection.upsert(
                ids=ids,
                documents=[c.text for c in chunks],
                embeddings=vectors,
                metadatas=[normalize_metadata(c.metadata) for c in chunks],
            )
            if len(self.collection.get(ids=ids, include=[])["ids"]) != len(ids):
                raise ValueError("Incomplete Chroma write")
            self.delete_chunk_ids(list(set(previous) - set(ids)))
        except Exception:
            self.delete_chunk_ids(list(set(ids) - set(snapshot["ids"])))
            if snapshot["ids"]:
                self.collection.upsert(
                    **{k: snapshot[k] for k in ("ids", "documents", "metadatas", "embeddings")}
                )
            raise

    def delete_chunk_ids(self, chunk_ids: list[str]) -> None:
        if chunk_ids:
            self.collection.delete(ids=chunk_ids)

    def update_chunk_metadata(self, chunk_ids: list[str], metadata: dict[str, Any]) -> None:
        if chunk_ids:
            self.collection.update(
                ids=chunk_ids,
                metadatas=[normalize_metadata(metadata) for _ in chunk_ids],
            )

    def update_chunks_metadata(
        self,
        chunks: list[PaperChunk],
        shared_metadata: dict[str, Any],
    ) -> None:
        if chunks:
            self.collection.update(
                ids=[chunk.id for chunk in chunks],
                metadatas=[
                    normalize_metadata({**chunk.metadata, **shared_metadata}) for chunk in chunks
                ],
            )

    def delete_source(self, source_path: str) -> None:
        self.collection.delete(where={"source_path": source_path})

    def count(self) -> int:
        return self.collection.count()

    def get_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        result = self.collection.get(ids=[chunk_id], include=["documents", "metadatas"])
        if not result["ids"]:
            return None
        return {
            "id": result["ids"][0],
            "text": result["documents"][0],
            "metadata": result["metadatas"][0],
        }

    def list_chunks(
        self,
        where: dict[str, Any] | None = None,
        limit: int | None = None,
        offset: int | None = None,
    ) -> dict[str, Any]:
        return self.collection.get(where=where, limit=limit, offset=offset)

    def query_vector(self, query: str, top_k: int) -> dict[str, Any]:
        vector = self.embeddings.embed_query(query)
        return self.collection.query(
            query_embeddings=[vector],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
