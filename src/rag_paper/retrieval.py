from __future__ import annotations

import json
import re
import threading
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from rag_paper.config import AppConfig
from rag_paper.catalog import Catalog, items
from rag_paper.embeddings import build_embedding_provider
from rag_paper.logging import logger
from rag_paper.manifest import IndexManifest
from rag_paper.models import SearchResult
from rag_paper.ranking import PaperRanking, query_key
from rag_paper.reranker import RerankerProvider, build_reranker_provider
from rag_paper.store import ChromaPaperStore


# CJK characters are matched one-at-a-time so a Chinese run yields per-character
# tokens; otherwise the whole run collapses into a single giant token and BM25
# can never match a Chinese query. Latin/alphanumeric runs match as whole words.
TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[^\W\u4e00-\u9fff]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall((text or "").lower())


def chroma_metadata_filter(
    *,
    year: int | None = None,
    file_name: str | None = None,
) -> dict[str, Any] | None:
    filters: list[dict[str, Any]] = []
    if year:
        filters.append({"year": year})
    if file_name:
        filters.append({"file_name": file_name})
    if not filters:
        return None
    if len(filters) == 1:
        return filters[0]
    return {"$and": filters}


def metadata_matches(
    metadata: dict[str, Any],
    *,
    author: str | None = None,
    year: int | None = None,
    tag: str | None = None,
    file_name: str | None = None,
) -> bool:
    if year is not None and metadata.get("year") != year:
        return False
    if file_name is not None and metadata.get("file_name") != file_name:
        return False
    if author and author.lower() not in str(metadata.get("authors", "")).lower():
        return False
    if tag and tag.strip().casefold() not in {t.casefold() for t in items(metadata.get("tags"))}:
        return False
    return True


class RetrievalStats:
    def __init__(self, path: Path) -> None:
        self.path = path

    def write(self, payload: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **payload,
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


class BM25Corpus:
    """A reusable BM25 index over the full chunk corpus.

    Tokenization and the BM25Okapi structure are built once; per-query filters
    are applied after scoring, so a single index serves every query regardless
    of author/year/tag/file_name filters. IDF is computed over the full corpus,
    which is more stable than re-scoring a filtered subset on every call.
    """

    def __init__(
        self, ids: list[str], documents: list[str], metadatas: list[dict[str, Any]]
    ) -> None:
        self.ids = ids
        self.documents = documents
        self.metadatas = metadatas
        self.ranking = PaperRanking(ids, documents, metadatas)
        self._tokenized = [tokenize(document) for document in documents]
        self.bm25: BM25Okapi | None = BM25Okapi(self._tokenized) if self._tokenized else None

    def score(
        self,
        query: str,
        *,
        top_k: int,
        author: str | None = None,
        year: int | None = None,
        tag: str | None = None,
        file_name: str | None = None,
    ) -> dict[str, SearchResult]:
        if self.bm25 is None:
            return {}
        raw_scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(
            (
                (index, float(score))
                for index, score in enumerate(raw_scores)
                if metadata_matches(
                    self.metadatas[index],
                    author=author,
                    year=year,
                    tag=tag,
                    file_name=file_name,
                )
            ),
            key=lambda item: item[1],
            reverse=True,
        )
        ranked = ranked[:top_k]
        max_score = max((score for _, score in ranked), default=0.0) or 1.0

        results: dict[str, SearchResult] = {}
        for index, score in ranked:
            normalized = score / max_score
            results[self.ids[index]] = SearchResult(
                chunk_id=self.ids[index],
                text=self.documents[index],
                metadata=self.metadatas[index],
                score=normalized,
                bm25_score=normalized,
            )
        return results


class HybridRetriever:
    def __init__(self, config: AppConfig) -> None:
        embeddings = build_embedding_provider(config)
        self.store = ChromaPaperStore(config.chroma_dir, config.chroma.collection, embeddings)
        self.config = config
        try:
            self.library = Catalog(config, self.store)
            self.stats = RetrievalStats(config.stats_path)
            # The manifest is rewritten on every index/delete/metadata-refresh, so its
            # mtime is a cheap "the library changed" signal for a long-lived server.
            self._manifest_path = config.chroma_dir / "index_manifest.json"
            self._reload_generation: int | None = self._current_generation()
            self._reload_lock = threading.Lock()
            self.resident = False
            self._bm25_corpus: BM25Corpus | None = None
            self._bm25_corpus_count: int | None = None
            self._reranker: RerankerProvider | None = build_reranker_provider(config)
        except BaseException:
            self.store.close()
            raise

    def close(self) -> None:
        try:
            if self._reranker is not None:
                self._reranker.close()
        finally:
            self._bm25_corpus = None
            self.store.close()

    def invalidate(self) -> None:
        """Keep the resident Chroma handle and discard even same-size BM25 snapshots."""
        with self._reload_lock:
            self._bm25_corpus = None
            self._bm25_corpus_count = None
            self._reload_generation = self._current_generation()

    def _current_generation(self) -> int | None:
        """Manifest mtime (ns) as a staleness signal; None when no manifest yet."""
        try:
            return self._manifest_path.stat().st_mtime_ns
        except OSError:
            return None

    def _refresh_if_stale(self) -> None:
        """Watch the manifest for in-process metadata edits and legacy callers."""
        generation = self._current_generation()
        if generation == self._reload_generation:
            return
        with self._reload_lock:
            # Re-check under the lock: another query may have reloaded already.
            generation = self._current_generation()
            if generation == self._reload_generation:
                return
            if not self.resident:
                self.store.reload()
            self._bm25_corpus = None
            self._bm25_corpus_count = None
            self._reload_generation = generation
            logger.info(
                "retrieval.hot_reload",
                generation=generation,
                manifest=str(self._manifest_path),
            )

    def _filters(self, year, file_name, tag, author):
        where = chroma_metadata_filter(year=year, file_name=file_name)
        if not (tag or author):
            return where, tag
        with self.library.db() as db:
            if tag:
                tag = self.library.tag(db, tag)
            # Keep legacy, unmigrated rows eligible, even when both catalogs coexist.
            paths = {path for (path,) in db.execute("SELECT path FROM files")}
            if not paths or paths != IndexManifest(self._manifest_path).payload["files"].keys():
                return where, tag
            sql = "SELECT id FROM papers WHERE EXISTS(SELECT 1 FROM files WHERE paper=id)"
            args = []
            if tag:
                sql += " AND EXISTS(SELECT 1 FROM paper_tags WHERE paper=id AND name=?)"
                args.append(tag.casefold())
            if author:
                db.create_function("casefold", 1, str.casefold)
                sql += " AND EXISTS(SELECT 1 FROM authors WHERE paper=id AND instr(casefold(name),?)>0)"
                args.append(author.casefold())
            ids = [r[0] for r in db.execute(sql, args)]
        if not ids:
            return where, tag
        restrict = {"paper_id": {"$in": ids}}
        return ({"$and": [where, restrict]} if where else restrict), tag

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        author: str | None = None,
        year: int | None = None,
        tag: str | None = None,
        file_name: str | None = None,
        group_by_paper: bool = False,
    ) -> list[SearchResult]:
        self._refresh_if_stale()
        top_k = top_k or self.config.retrieval.default_top_k
        where, tag = self._filters(year, file_name, tag, author)
        vector_results = self._vector_search(
            query, where, author=author, tag=tag, year=year, file_name=file_name
        )
        corpus = self._get_bm25_corpus()
        filters = dict(author=author, tag=tag, year=year, file_name=file_name)
        bm25_results = corpus.score(query, top_k=self.config.retrieval.bm25_top_k, **filters)
        merged = self._merge(vector_results, bm25_results)
        # Resolve identifiers outside both top-k budgets. Only the representative
        # chunk is pinned, so other passages compete on their own relevance.
        exact = []
        key = query_key(query)
        for i in corpus.ranking.lookup.get(key, ()):
            meta = corpus.metadatas[i]
            if metadata_matches(meta, **filters):
                cid = corpus.ids[i]
                hit = merged.pop(cid, None)
                hit = hit or SearchResult(cid, corpus.documents[i], meta, score=0.0)
                exact.append(replace(hit, exact_match=key[0]))
        ranked = sorted(
            merged.values(),
            key=lambda hit: hit.score * corpus.ranking.weights.get(hit.chunk_id, 1.0),
            reverse=True,
        )
        ranked = exact + ranked
        if self._reranker is not None and ranked:
            ranked = self._rerank(query, ranked, corpus.ranking.weights)
        if group_by_paper:
            # Consider the full candidate pool (not just top_k chunks) so highly
            # represented papers don't crowd out breadth.
            results = _group_by_paper(ranked, top_k=top_k)
        else:
            results = ranked[:top_k]
        self.stats.write(
            {
                "event": "search",
                "query": query,
                "top_k": top_k,
                "group_by_paper": group_by_paper,
                "reranked": any(hit.rerank_score is not None for hit in ranked),
                "exact_matches": len(exact),
                "fusion": self.config.retrieval.fusion,
                "filters": {"author": author, "year": year, "tag": tag, "file_name": file_name},
                "vector_hits": len(vector_results),
                "bm25_hits": len(bm25_results),
                "returned": len(results),
            }
        )
        logger.info("retrieval.search", query=query, returned=len(results), filters=where)
        return results

    def _rerank(
        self, query: str, ranked: list[SearchResult], weights: dict[str, float] | None = None
    ) -> list[SearchResult]:
        budget = self.config.reranker.top_k
        candidates = ranked[:budget]
        try:
            scores = self._reranker.score_pairs(  # type: ignore[union-attr]
                [(query, candidate.text) for candidate in candidates]
            )
        except Exception as exc:  # noqa: BLE001 - reranker unavailable: fall back to fused order
            logger.warning("reranker.failed", error=str(exc))
            return ranked
        if len(scores) != len(candidates):
            logger.warning("reranker.incomplete", expected=len(candidates), received=len(scores))
            return ranked
        reranked = [
            replace(candidate, rerank_score=score) for candidate, score in zip(candidates, scores)
        ]
        # Normalize across the rerank window so RRF and linear fusion have
        # comparable influence. Preserve raw scores for diagnostics.
        peak = max((r.score for r in candidates), default=0.0) or 1.0
        weights = weights or {}

        def relevance(hit):
            blend = 0.6 * (hit.rerank_score or 0.0) + 0.4 * hit.score / peak
            return blend * weights.get(hit.chunk_id, 1.0)

        # Score pinned hits for diagnostics too. Keep the whole exact prefix
        # ahead of ordinary passages even when it exceeds the scoring window.
        scored = reranked + ranked[budget:]
        pinned = [hit for hit in scored if hit.exact_match]
        ordinary = [hit for hit in reranked if not hit.exact_match]
        ordinary.sort(key=relevance, reverse=True)
        return pinned + ordinary + [hit for hit in ranked[budget:] if not hit.exact_match]

    def search_by_metadata(
        self,
        *,
        author: str | None = None,
        year: int | None = None,
        tag: str | None = None,
        file_name: str | None = None,
        limit: int = 20,
        group_by_paper: bool = False,
    ) -> list[SearchResult]:
        self._refresh_if_stale()
        where, tag = self._filters(year, file_name, tag, author)
        payload = self.store.list_chunks(where=where)
        results = [
            SearchResult(
                chunk_id=chunk_id,
                text=document,
                metadata=metadata,
                score=1.0,
            )
            for chunk_id, document, metadata in zip(
                payload.get("ids", []),
                payload.get("documents", []),
                payload.get("metadatas", []),
            )
            if metadata_matches(
                metadata,
                author=author,
                year=year,
                tag=tag,
                file_name=file_name,
            )
        ]
        if group_by_paper:
            # No relevance ranking here, so represent each paper by its earliest
            # chunk (lowest chunk_index; abstract chunks sort last) before folding
            # to one chunk per paper.
            results = sorted(results, key=lambda r: _chunk_index_key(r.metadata))
            results = _group_by_paper(results, top_k=limit)
        else:
            results = results[:limit]
        self.stats.write(
            {
                "event": "search_by_metadata",
                "filters": {"author": author, "year": year, "tag": tag, "file_name": file_name},
                "group_by_paper": group_by_paper,
                "returned": len(results),
            }
        )
        return results

    def get_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        item = self.store.get_chunk(chunk_id)
        if item is None:
            return None
        item["metadata"] = _without_source_path(item["metadata"])
        return item

    def export_context(self, chunk_ids: list[str]) -> str:
        sections: list[str] = []
        for chunk_id in chunk_ids:
            item = self.get_chunk(chunk_id)
            if not item:
                continue
            metadata = item["metadata"]
            title = metadata.get("title") or metadata.get("file_name") or chunk_id
            header = [f"## {title}", f"- chunk_id: {chunk_id}"]
            doi = metadata.get("doi")
            if doi:
                header.append(f"- doi: {doi}")
            sections.append("\n".join([*header, "", item["text"]]))
        self.stats.write(
            {"event": "export_context", "chunk_ids": chunk_ids, "returned": len(sections)}
        )
        return "\n\n---\n\n".join(sections)

    def _vector_search(
        self,
        query: str,
        where: dict[str, Any] | None,
        *,
        author: str | None,
        tag: str | None,
        year: int | None,
        file_name: str | None,
    ) -> dict[str, SearchResult]:
        raw = self.store.collection.query(
            query_embeddings=[self.store.embeddings.embed_query(query)],
            n_results=max(
                self.config.retrieval.vector_top_k, self.config.retrieval.default_top_k * 3
            ),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        ids = raw.get("ids", [[]])[0]
        documents = raw.get("documents", [[]])[0]
        metadatas = raw.get("metadatas", [[]])[0]
        distances = raw.get("distances", [[]])[0]

        results: dict[str, SearchResult] = {}
        for chunk_id, document, metadata, distance in zip(ids, documents, metadatas, distances):
            if not metadata_matches(
                metadata,
                author=author,
                year=year,
                tag=tag,
                file_name=file_name,
            ):
                continue
            similarity = max(0.0, 1.0 - float(distance))
            results[chunk_id] = SearchResult(
                chunk_id=chunk_id,
                text=document,
                metadata=metadata,
                score=similarity,
                vector_score=similarity,
            )
        return dict(list(results.items())[: self.config.retrieval.vector_top_k])

    def _get_bm25_corpus(self) -> BM25Corpus:
        # Concurrent first searches should build only one full copy of the corpus.
        with self._reload_lock:
            return self._load_bm25_corpus()

    def _load_bm25_corpus(self) -> BM25Corpus:
        # _refresh_if_stale() (called at query entry) reloads the store and clears
        # _bm25_corpus when the manifest changes, so a long-lived server picks up
        # CLI writes. The count check below is a cheap defensive fallback that
        # also rebuilds if the live chunk count ever drifts (count() is a single
        # Chroma call), keeping steady-state queries off the O(N) rebuild.
        count = self.store.count()
        if self._bm25_corpus is None or self._bm25_corpus_count != count:
            payload = self.store.list_chunks()
            self._bm25_corpus = BM25Corpus(
                ids=list(payload.get("ids", [])),
                documents=list(payload.get("documents", [])),
                metadatas=list(payload.get("metadatas", [])),
            )
            self._bm25_corpus_count = count
        return self._bm25_corpus

    def _bm25_search(
        self,
        query: str,
        *,
        author: str | None,
        tag: str | None,
        year: int | None,
        file_name: str | None,
    ) -> dict[str, SearchResult]:
        corpus = self._get_bm25_corpus()
        return corpus.score(
            query,
            top_k=self.config.retrieval.bm25_top_k,
            author=author,
            year=year,
            tag=tag,
            file_name=file_name,
        )

    def _merge(
        self,
        vector_results: dict[str, SearchResult],
        bm25_results: dict[str, SearchResult],
    ) -> dict[str, SearchResult]:
        if self.config.retrieval.fusion == "rrf":
            fused = self._rrf_scores(vector_results, bm25_results)
        else:
            fused = self._linear_scores(vector_results, bm25_results)

        merged: dict[str, SearchResult] = {}
        chunk_ids = list(vector_results)
        chunk_ids += [cid for cid in bm25_results if cid not in vector_results]
        for chunk_id in chunk_ids:
            vector_hit = vector_results.get(chunk_id)
            bm25_hit = bm25_results.get(chunk_id)
            base = vector_hit or bm25_hit
            merged[chunk_id] = SearchResult(
                chunk_id=chunk_id,
                text=base.text,
                metadata=base.metadata,
                score=fused[chunk_id],
                vector_score=(vector_hit.vector_score or 0.0) if vector_hit else 0.0,
                bm25_score=(bm25_hit.bm25_score or 0.0) if bm25_hit else 0.0,
            )
        return merged

    def _rrf_scores(
        self,
        vector_results: dict[str, SearchResult],
        bm25_results: dict[str, SearchResult],
    ) -> dict[str, float]:
        # Reciprocal Rank Fusion: combine ranks, not scores, so the result is
        # immune to the very different distributions of cosine similarity and BM25.
        # Each retriever's dict is already in rank order by insertion.
        k = self.config.retrieval.rrf_k
        scores: dict[str, float] = defaultdict(float)
        for rank, chunk_id in enumerate(vector_results.keys(), start=1):
            scores[chunk_id] += 1.0 / (k + rank)
        for rank, chunk_id in enumerate(bm25_results.keys(), start=1):
            scores[chunk_id] += 1.0 / (k + rank)
        return scores

    def _linear_scores(
        self,
        vector_results: dict[str, SearchResult],
        bm25_results: dict[str, SearchResult],
    ) -> dict[str, float]:
        vector_weight = self.config.retrieval.vector_weight
        bm25_weight = self.config.retrieval.bm25_weight
        scores: dict[str, float] = {}
        chunk_ids = list(vector_results)
        chunk_ids += [cid for cid in bm25_results if cid not in vector_results]
        for chunk_id in chunk_ids:
            vector_hit = vector_results.get(chunk_id)
            bm25_hit = bm25_results.get(chunk_id)
            vector_score = (vector_hit.vector_score or 0.0) if vector_hit else 0.0
            bm25_score = (bm25_hit.bm25_score or 0.0) if bm25_hit else 0.0
            scores[chunk_id] = vector_weight * vector_score + bm25_weight * bm25_score
        return scores


def _chunk_index_key(metadata: dict[str, Any]) -> int:
    """Sort key for picking a paper's representative chunk: lowest chunk_index.

    Abstract chunks (and any chunk without chunk_index) sort last so a body chunk
    represents the paper.
    """
    index = metadata.get("chunk_index")
    return index if isinstance(index, int) else 10**9


def _paper_group_key(metadata: dict[str, Any], chunk_id: str) -> str:
    """Group key for folding chunks by paper.

    Prefer the content ID. For legacy records, use the DOI to group copies
    across roots, then fall back to the source path or chunk ID.
    """
    if metadata.get("paper_id"):
        return f"sha256:{metadata['paper_id']}"
    doi = metadata.get("doi")
    if isinstance(doi, str) and doi.strip():
        return f"doi:{doi.strip().lower()}"
    return str(metadata.get("source_path") or chunk_id)


def _group_by_paper(ranked: list[SearchResult], *, top_k: int) -> list[SearchResult]:
    """Collapse ranked chunks to the best chunk per paper.

    Keeps the highest-scoring chunk for each distinct paper (keyed by DOI when
    available, else source_path) and records how many of the ranked chunks
    belonged to that paper plus their ids, so a caller (typically an LLM) sees
    coverage breadth instead of one paper's chunks crowding the whole result set.
    Returns up to ``top_k`` papers in score order.
    """
    best: dict[str, SearchResult] = {}
    counts: dict[str, int] = {}
    other_ids: dict[str, list[str]] = {}
    order: list[str] = []
    for result in ranked:
        key = _paper_group_key(result.metadata, result.chunk_id)
        counts[key] = counts.get(key, 0) + 1
        if key not in best:
            best[key] = result
            other_ids[key] = []
            order.append(key)
        else:
            other_ids[key].append(result.chunk_id)

    grouped: list[SearchResult] = []
    for key in order[:top_k]:
        grouped.append(replace(best[key], chunk_count=counts[key], other_chunk_ids=other_ids[key]))
    return grouped


def _without_source_path(metadata: Any) -> Any:
    """Drop ``source_path`` from metadata before returning to MCP clients.

    The filesystem path is an implementation detail (grouping, deletion) and is
    not useful to an LLM consuming the Zotero-assist tools, so it is stripped at
    the response boundary.
    """
    if not isinstance(metadata, dict):
        return metadata
    return {key: value for key, value in metadata.items() if key != "source_path"}


def result_to_dict(result: SearchResult, *, max_text_chars: int | None = None) -> dict[str, Any]:
    text = result.text
    if max_text_chars is not None and len(text) > max_text_chars:
        text = text[:max_text_chars].rstrip() + " …"
    payload: dict[str, Any] = {
        "chunk_id": result.chunk_id,
        "score": result.score,
        "vector_score": result.vector_score,
        "bm25_score": result.bm25_score,
        "metadata": _without_source_path(result.metadata),
        "text": text,
    }
    if result.chunk_count is not None:
        payload["chunk_count"] = result.chunk_count
    if result.other_chunk_ids is not None:
        payload["other_chunk_ids"] = result.other_chunk_ids
    if result.exact_match:
        payload["exact_match"] = result.exact_match
    if result.rerank_score is not None:
        payload["rerank_score"] = result.rerank_score
    return payload
