from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable
from contextlib import ExitStack, closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from traceback import format_exception_only
from typing import Any


from rag_paper.catalog import FIELDS, Catalog
from rag_paper.chunking import chunk_document
from rag_paper.config import AppConfig
from rag_paper.embeddings import build_embedding_provider
from rag_paper.logging import logger
from rag_paper.manifest import IndexManifest, file_sha256
from rag_paper.metadata import metadata_for_pdf, save_json_atomic
from rag_paper.pdf import extract_pdf_text
from rag_paper.store import (
    ChromaPaperStore,
    normalize_metadata,
    close_chroma_client,
    open_chroma_collection,
)


INDEX_LOG_ROWS = 5


@dataclass(frozen=True)
class IndexProgress:
    stage: str
    file_name: str
    processed: int
    total: int
    embedded: int = 0
    chunks: int = 0
    log_lines: tuple[str, ...] = ()


@dataclass(frozen=True)
class IndexSummary:
    indexed_files: int
    skipped_files: int
    chunks: int
    enriched_metadata_files: int = 0
    failed_metadata_files: int = 0
    duplicate_files: int = 0
    # Per-paper identifiers (file_name/title/doi/year/chunks) for the papers this
    # run actually indexed, so an AI assistant reading the index status can look
    # up the affected papers. Capped at _STATUS_PAPERS_CAP; updated_papers_total
    # holds the true count when truncated.
    updated_papers: list[dict[str, Any]] = field(default_factory=list)
    updated_papers_total: int = 0


@dataclass(frozen=True)
class RefreshSummary:
    papers: int
    chunks_updated: int
    skipped_papers: int
    updated_papers: list[dict[str, Any]] = field(default_factory=list)
    updated_papers_total: int = 0


# Cap the per-paper list stored in each index-status record so a large --force
# re-index cannot bloat the status history. The true count is kept separately.
_STATUS_PAPERS_CAP = 50


def _index_status_paper_entry(
    pdf_path: Path, chunks: int, metadata_map: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Build a compact identifier record for a paper touched by an update.

    Includes the lookup keys an AI assistant needs (file_name / title / doi /
    year) plus the chunk count, drawn from the (possibly enriched) metadata.
    """
    metadata = metadata_for_pdf(metadata_map, pdf_path)
    return {
        "paper_id": metadata.get("paper_id", ""),
        "file_name": pdf_path.name,
        "title": str(metadata.get("title") or ""),
        "doi": str(metadata.get("doi") or ""),
        "year": metadata.get("year"),
        "chunks": chunks,
    }


@dataclass(frozen=True)
class PdfCandidate:
    path: Path
    root_path: Path
    tags: tuple[str, ...]


@dataclass(frozen=True)
class IndexTarget:
    candidate: PdfCandidate
    digest: str | None


@dataclass(frozen=True)
class RootPlanSummary:
    root_path: str
    files: int


@dataclass(frozen=True)
class IndexPlan:
    total_files: int
    roots: tuple[RootPlanSummary, ...]


@dataclass(frozen=True)
class SkipMarkerHit:
    directory: Path
    marker_path: Path
    marker: str
    root_path: Path | None = None


def discover_pdfs(
    pdf_dir: Path,
    skip_marker_file: str = "",
    *,
    skip_marker_hits: list[SkipMarkerHit] | None = None,
) -> list[Path]:
    if not pdf_dir.exists():
        raise FileNotFoundError(f"PDF directory not found: {pdf_dir}")

    marker = skip_marker_file.strip()
    pdfs: list[Path] = []
    resolved_root = pdf_dir.resolve()
    visited: set[Path] = set()

    def walk(directory: Path) -> None:
        # Windows junctions can leave the root or loop back to an ancestor.
        resolved = directory.resolve()
        if resolved in visited or not resolved.is_relative_to(resolved_root):
            return
        visited.add(resolved)
        if marker and (directory / marker).exists():
            marker_path = directory / marker
            if skip_marker_hits is not None:
                skip_marker_hits.append(
                    SkipMarkerHit(
                        directory=directory,
                        marker_path=marker_path,
                        marker=marker,
                        root_path=pdf_dir,
                    )
                )
            logger.info("index.skip_marked_dir", dir=str(directory), marker=marker)
            return

        for path in sorted(directory.iterdir()):
            if path.is_symlink():
                continue
            if path.is_dir():
                walk(path)
            elif path.is_file() and path.suffix.lower() == ".pdf":
                pdfs.append(path)

    walk(pdf_dir)
    return pdfs


def discover_configured_pdfs(
    config: AppConfig,
    *,
    skip_marker_hits: list[SkipMarkerHit] | None = None,
) -> list[PdfCandidate]:
    pdfs: dict[str, PdfCandidate] = {}
    roots = [
        (root, Path(root_path).expanduser().resolve())
        for root in config.papers
        for root_path in root.root_paths
    ]
    root_count = len(roots)
    for root in config.papers:
        for raw_root_path in root.root_paths:
            root_path = Path(raw_root_path).expanduser().resolve()
            if not root_path.exists() and root_count > 1:
                logger.warning("index.skip_missing_paper_root", root=str(root_path))
                continue
            for pdf_path in discover_pdfs(
                root_path,
                skip_marker_file=root.skip_marker_file,
                skip_marker_hits=skip_marker_hits,
            ):
                resolved = pdf_path.resolve()
                key = str(resolved)
                if key not in pdfs:
                    pdfs[key] = PdfCandidate(
                        path=resolved,
                        root_path=root_path,
                        tags=tuple(root.tags),
                    )
    return list(pdfs.values())


def find_skip_markers_for_file(config: AppConfig, pdf_path: Path) -> list[SkipMarkerHit]:
    pdf_path = pdf_path.expanduser().resolve()
    hits: list[SkipMarkerHit] = []
    seen: set[tuple[str, str]] = set()

    for root in config.papers:
        marker = root.skip_marker_file.strip()
        if not marker:
            continue
        configured_roots = [Path(root_path).expanduser().resolve() for root_path in root.root_paths]
        matching_roots = [
            root_path for root_path in configured_roots if _is_relative_to(pdf_path, root_path)
        ]
        search_roots = matching_roots or [None]
        for search_root in search_roots:
            for directory in _candidate_parent_dirs(pdf_path.parent, search_root):
                marker_path = directory / marker
                if not marker_path.exists():
                    continue
                key = (str(marker_path), marker)
                if key in seen:
                    continue
                seen.add(key)
                hits.append(
                    SkipMarkerHit(
                        directory=directory,
                        marker_path=marker_path,
                        marker=marker,
                        root_path=search_root,
                    )
                )
    return hits


def _candidate_parent_dirs(start: Path, stop_at: Path | None) -> list[Path]:
    directories: list[Path] = []
    current = start
    while True:
        directories.append(current)
        if stop_at is not None and current == stop_at:
            break
        if current.parent == current:
            break
        current = current.parent
    return directories


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _build_index_plan(targets: list[IndexTarget]) -> IndexPlan:
    root_counts: dict[str, int] = defaultdict(int)
    for target in targets:
        root_counts[str(target.candidate.root_path)] += 1
    roots = tuple(
        RootPlanSummary(root_path=root_path, files=files)
        for root_path, files in root_counts.items()
    )
    return IndexPlan(total_files=len(targets), roots=roots)


def _prepare_index_targets(
    candidates: list[PdfCandidate],
    manifest: IndexManifest,
    *,
    force: bool,
    only_new: bool,
    max_files: int | None,
) -> tuple[list[IndexTarget], int]:
    targets: list[IndexTarget] = []
    skipped_files = 0

    for index, candidate in enumerate(candidates):
        if max_files is not None and len(targets) >= max_files:
            skipped_files += len(candidates) - index
            break

        if only_new and manifest.get(candidate.path):
            skipped_files += 1
            logger.info("index.skip_existing", file=str(candidate.path))
            continue

        digest: str | None = None
        if not force:
            if manifest.has_same_stat(candidate.path):
                skipped_files += 1
                logger.info("index.skip_current_stat", file=str(candidate.path))
                continue

            digest = file_sha256(candidate.path)
            if manifest.is_current(candidate.path, digest):
                skipped_files += 1
                logger.info("index.skip_current_sha256", file=str(candidate.path))
                continue

        targets.append(IndexTarget(candidate=candidate, digest=digest))

    return targets, skipped_files


def load_failed_index_paths(path: Path) -> list[Path]:
    if not path.exists():
        return []
    paths: list[Path] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            file_path = item.get("file")
            if isinstance(file_path, str):
                paths.append(Path(file_path).expanduser().resolve())
    return paths


def record_index_failure(path: Path, pdf_path: Path, exc: BaseException) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "file": str(pdf_path),
        "error_type": type(exc).__name__,
        "error": "".join(format_exception_only(type(exc), exc)).strip(),
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def clear_index_failure(path: Path, pdf_path: Path) -> None:
    if not path.exists():
        return
    resolved = str(pdf_path.expanduser().resolve())
    remaining: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                remaining.append(line)
                continue
            if item.get("file") != resolved:
                remaining.append(line)
    with path.open("w", encoding="utf-8") as f:
        f.writelines(remaining)


def run_indexing(
    config: AppConfig,
    *,
    store: ChromaPaperStore | None = None,
    restrict_roots: bool = False,
    skip_enrichment: bool = False,
    force: bool = False,
    file_path: str | None = None,
    only_new: bool = False,
    retry_failed: bool = False,
    max_files: int | None = None,
    on_progress: Callable[[IndexProgress], None] | None = None,
    confirm_plan: Callable[[IndexPlan], None] | None = None,
    confirm_skip_markers: Callable[[tuple[SkipMarkerHit, ...]], None] | None = None,
) -> IndexSummary:
    manifest = IndexManifest(config.chroma_dir / "index_manifest.json")
    library = Catalog(config)
    metadata_map = library.metadata_map()

    def candidate_for(path):
        for group in config.papers:
            for raw in group.root_paths:
                root = Path(raw).expanduser().resolve()
                if path.is_relative_to(root):
                    return PdfCandidate(path=path, root_path=root, tags=tuple(group.tags))
        return PdfCandidate(path=path, root_path=path.parent, tags=())

    if retry_failed:
        candidates = [
            candidate_for(path.resolve())
            for path in load_failed_index_paths(config.index_failed_path)
            if path.exists() and path.suffix.lower() == ".pdf"
        ]
        skip_marker_hits = []
    elif file_path:
        pdf_path = Path(file_path).expanduser().resolve()
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
            raise ValueError(f"Only .pdf files can be indexed: {pdf_path}")
        skip_marker_hits = find_skip_markers_for_file(config, pdf_path)
        candidates = [candidate_for(pdf_path)]
    else:
        skip_marker_hits = []
        candidates = discover_configured_pdfs(config, skip_marker_hits=skip_marker_hits)

    if restrict_roots:
        # Revalidate every source, including retry logs and resolved symlinks.
        roots = config.paper_dirs
        for candidate in candidates:
            if not any(candidate.path.resolve().is_relative_to(root) for root in roots):
                raise ValueError("PDF must be inside a configured paper root.")
    if skip_marker_hits and confirm_skip_markers is not None:
        confirm_skip_markers(tuple(skip_marker_hits))

    embeddings = store.embeddings if store is not None else None
    duplicate_files = 0
    if config.dedup.enabled:
        from rag_paper.dedup import filter_duplicate_candidates

        if config.dedup.semantic_enabled and embeddings is None:
            embeddings = build_embedding_provider(config)
        original_candidate_count = len(candidates)
        candidates, duplicate_pairs = filter_duplicate_candidates(
            config,
            candidates,
            metadata_map=metadata_map,
            embeddings=embeddings,
        )
        duplicate_files = len({pair.duplicate_path for pair in duplicate_pairs})
        if config.dedup.action == "skip":
            duplicate_files = original_candidate_count - len(candidates)

    effective_max_files = config.indexing.max_files if max_files is None else max_files
    targets, skipped_files = _prepare_index_targets(
        candidates,
        manifest,
        force=force,
        only_new=only_new,
        max_files=effective_max_files,
    )
    if config.dedup.enabled and config.dedup.action == "skip":
        skipped_files += duplicate_files
    plan = _build_index_plan(targets)
    if confirm_plan is not None:
        confirm_plan(plan)
    if not targets:
        return IndexSummary(
            indexed_files=0,
            skipped_files=skipped_files,
            chunks=0,
            duplicate_files=duplicate_files,
        )

    with ExitStack() as resources:
        if store is None:
            if embeddings is None:
                embeddings = build_embedding_provider(config)
            store = resources.enter_context(
                closing(ChromaPaperStore(config.chroma_dir, config.chroma.collection, embeddings))
            )
        return _index_targets(
            config,
            library,
            store,
            metadata_map,
            manifest,
            targets,
            skipped_files,
            duplicate_files,
            force,
            only_new,
            on_progress,
            skip_enrichment=skip_enrichment,
        )


def _index_targets(
    config,
    library,
    store,
    metadata_map,
    manifest,
    targets,
    skipped_files,
    duplicate_files,
    force,
    only_new,
    on_progress,
    *,
    skip_enrichment: bool,
):
    library.store = store
    base_metadata = {}
    indexed_files = 0
    indexed_chunks = 0
    enriched_metadata_files = 0
    failed_metadata_files = 0
    post_index_enrichment_targets = []
    indexed_paper_tuples: list[tuple[Path, int]] = []

    def report(stage: str, embedded: int = 0, total_chunks: int = 0, *, finished: bool = False):
        if on_progress:
            on_progress(
                IndexProgress(
                    stage,
                    pdf_path.name,
                    position + int(finished),
                    len(targets),
                    embedded,
                    total_chunks,
                )
            )

    try:
        for position, target in enumerate(targets):
            pdf_path = target.candidate.path
            report("Parsing")
            try:
                old_chunk_ids = (manifest.get(pdf_path) or {}).get("chunk_ids", [])
                digest = target.digest or file_sha256(pdf_path)
                extra_metadata = metadata_for_pdf(metadata_map, pdf_path)
                if extra_metadata.get("paper_id", digest) != digest:
                    extra_metadata = {}
                with library.db() as db:
                    existing = db.execute(
                        "SELECT metadata FROM papers WHERE id=?", (digest,)
                    ).fetchone()
                if existing:
                    extra_metadata = json.loads(existing[0])
                extra_metadata["paper_id"] = digest
                if target.candidate.tags:
                    from rag_paper.catalog import items

                    extra_metadata["tags"] = list(
                        dict.fromkeys([*items(extra_metadata.get("tags")), *target.candidate.tags])
                    )

                document = extract_pdf_text(pdf_path, extra_metadata=extra_metadata)
                if not document.text:
                    skipped_files += 1
                    logger.warning("index.empty_pdf_text", file=str(pdf_path))
                    report("Empty PDF", finished=True)
                    continue

                chunks = chunk_document(
                    document,
                    chunk_size=config.indexing.chunk_size,
                    chunk_overlap=config.indexing.chunk_overlap,
                )
                if file_sha256(pdf_path) != digest:
                    raise ValueError("File changed while indexing")
                new_ids = [chunk.id for chunk in chunks]
                report("Embedding", 0, len(chunks))

                def embedded(count: int):
                    report("Embedding" if count < len(chunks) else "Saving", count, len(chunks))

                store.replace_body(
                    chunks, old_chunk_ids, on_embedded=embedded if on_progress else None
                )
                manifest.update(pdf_path, digest, new_ids)
                manifest.save()
                library.register(pdf_path, digest, document.metadata)
                if not library.sync(digest):
                    failed_metadata_files += 1
                    logger.warning("index.sync_pending", paper_id=digest)
                base_metadata[pdf_path] = library.get(digest)["metadata"]
                metadata_map[str(pdf_path)] = {
                    **base_metadata[pdf_path],
                    "paper_id": digest,
                    "source_path": str(pdf_path),
                    "file_name": pdf_path.name,
                }
                clear_index_failure(config.index_failed_path, pdf_path)
            except Exception as exc:
                skipped_files += 1
                record_index_failure(config.index_failed_path, pdf_path, exc)
                logger.warning("index.file_failed", file=str(pdf_path), error=str(exc))
                report("Failed", finished=True)
                continue

            indexed_files += 1
            indexed_chunks += len(chunks)
            indexed_paper_tuples.append((pdf_path, len(chunks)))
            if config.metadata_enrichment.enabled and not skip_enrichment:
                from rag_paper.enrichment import enrich_targets, target_from_document

                enrichment_target = target_from_document(pdf_path, document.metadata, document.text)
                if config.metadata_enrichment.timing == "per_file":
                    report("Metadata", len(chunks), len(chunks))
                    enrichment_summary = enrich_targets(
                        config,
                        [enrichment_target],
                        metadata_map=metadata_map,
                        store=None,
                    )
                    enriched_metadata_files += enrichment_summary.updated_files
                    failed_metadata_files += enrichment_summary.failed_files
                    if enrichment_summary.updated_files:
                        library.ingest(
                            pdf_path,
                            base_metadata[pdf_path],
                            metadata_for_pdf(metadata_map, pdf_path),
                        )
                elif config.metadata_enrichment.timing == "after_index":
                    post_index_enrichment_targets.append((enrichment_target, pdf_path, chunks))

            logger.info(
                "index.file_complete",
                file=str(pdf_path),
                chunks=len(chunks),
                force=force,
                only_new=only_new,
            )
            report("Processed", len(chunks), len(chunks), finished=True)
    except KeyboardInterrupt:
        post_index_enrichment_targets.clear()
        manifest.save()
        logger.warning("index.interrupted", indexed_files=indexed_files, chunks=indexed_chunks)

    if config.metadata_enrichment.enabled and post_index_enrichment_targets:
        from rag_paper.enrichment import enrich_targets

        def report_metadata(path: Path, processed: int):
            if on_progress:
                on_progress(
                    IndexProgress(
                        "Metadata", path.name, processed, len(post_index_enrichment_targets)
                    )
                )

        enrichment_summary = enrich_targets(
            config,
            [target for target, _, _ in post_index_enrichment_targets],
            on_target=report_metadata,
            metadata_map=metadata_map,
            store=None,
        )
        enriched_metadata_files += enrichment_summary.updated_files
        failed_metadata_files += enrichment_summary.failed_files
        total = len(post_index_enrichment_targets)
        if on_progress and enrichment_summary.checked_files == total:
            report_metadata(post_index_enrichment_targets[-1][1], total)
        for i, (_, pdf_path, _) in enumerate(post_index_enrichment_targets):
            if on_progress:
                on_progress(IndexProgress("Syncing", pdf_path.name, i, total))
            if metadata_for_pdf(metadata_map, pdf_path).get("doi"):
                library.ingest(
                    pdf_path, base_metadata[pdf_path], metadata_for_pdf(metadata_map, pdf_path)
                )

        if on_progress:
            on_progress(IndexProgress("Syncing", pdf_path.name, total, total))

    manifest.save()
    updated_papers_all = [
        _index_status_paper_entry(pdf_path, chunk_count, metadata_map)
        for pdf_path, chunk_count in indexed_paper_tuples
    ]
    return IndexSummary(
        indexed_files=indexed_files,
        skipped_files=skipped_files,
        chunks=indexed_chunks,
        enriched_metadata_files=enriched_metadata_files,
        failed_metadata_files=failed_metadata_files,
        duplicate_files=duplicate_files,
        updated_papers=updated_papers_all[:_STATUS_PAPERS_CAP],
        updated_papers_total=len(updated_papers_all),
    )


def refresh_chunk_metadata(
    config: AppConfig,
    *,
    metadata_map: dict[str, dict[str, Any]] | None = None,
    store: ChromaPaperStore | None = None,
    on_progress: Callable[[IndexProgress], None] | None = None,
) -> RefreshSummary:
    """Reproject canonical metadata or apply explicit patches. Reuse body vectors."""
    library = Catalog(config, store)
    if metadata_map is None:
        metadata_map = library.metadata_map()

    with ExitStack() as resources:
        if store is None:
            client, collection = open_chroma_collection(config.chroma_dir, config.chroma.collection)
            resources.callback(close_chroma_client, client)
        else:
            collection = store.collection
        return _refresh_metadata(config, library, collection, metadata_map, resources, on_progress)


def _refresh_metadata(config, library, collection, metadata_map, resources, on_progress):
    payload = collection.get(include=["metadatas"])

    groups: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for chunk_id, metadata in zip(payload.get("ids", []), payload.get("metadatas", [])):
        if not isinstance(metadata, dict):
            continue
        source_path = str(metadata.get("source_path") or metadata.get("file_name") or chunk_id)
        groups[source_path].append((str(chunk_id), metadata))

    papers = 0
    chunks_updated = 0
    skipped_papers = 0
    updated_papers: list[dict[str, Any]] = []
    for position, (source_path, items) in enumerate(groups.items()):
        if on_progress:
            on_progress(IndexProgress("Syncing", Path(source_path).name, position, len(groups)))
        entry = metadata_for_pdf(metadata_map, Path(source_path))
        with library.db() as db:
            managed = db.execute(
                "SELECT metadata FROM files JOIN papers ON id=paper WHERE path=?", (source_path,)
            ).fetchone()
        if managed and entry:
            if library.store is None:
                library.store = resources.enter_context(
                    closing(
                        ChromaPaperStore(
                            config.chroma_dir,
                            config.chroma.collection,
                            build_embedding_provider(config),
                        )
                    )
                )
            previous = json.loads(managed[0])
            # Compatibility import is a patch. Explicit nulls clear fields.
            if not library.ingest(Path(source_path), previous, {**previous, **entry}):
                skipped_papers += 1
                continue
            papers += 1
            chunks_updated += len(items)
            updated_papers.append(
                dict(
                    file_name=Path(source_path).name,
                    chunks=len(items),
                    **{k: entry.get(k) for k in ("doi", "title", "year")},
                )
            )
            continue
        corrected = {
            key: value
            for key, value in metadata_for_pdf(metadata_map, Path(source_path)).items()
            if value not in ("", None, [])
        }
        if not corrected and not entry.keys() & FIELDS:
            skipped_papers += 1
            continue
        ids = [chunk_id for chunk_id, _ in items]
        metadatas = [normalize_metadata({**meta, **corrected}) for _, meta in items]
        for m in metadatas:
            m.update({k: None for k, v in entry.items() if k in FIELDS and v in (None, "", [])})
        collection.update(ids=ids, metadatas=metadatas)
        papers += 1
        chunks_updated += len(ids)
        updated_papers.append(
            {
                "file_name": Path(source_path).name,
                "title": str(corrected.get("title") or ""),
                "doi": str(corrected.get("doi") or ""),
                "year": corrected.get("year"),
                "chunks": len(ids),
            }
        )

    if on_progress:
        on_progress(IndexProgress("Syncing", "", len(groups), len(groups)))
    logger.info(
        "index.metadata_refresh",
        papers=papers,
        chunks_updated=chunks_updated,
        skipped_papers=skipped_papers,
    )
    # Metadata refresh does not change chunk count, so a long-lived MCP server's
    # count-based cache would never notice it. Rewrite the manifest to bump its
    # mtime — the retriever treats that as a "library changed" reload signal.
    IndexManifest(config.chroma_dir / "index_manifest.json").save()
    return RefreshSummary(
        papers=papers,
        chunks_updated=chunks_updated,
        skipped_papers=skipped_papers,
        updated_papers=updated_papers[:_STATUS_PAPERS_CAP],
        updated_papers_total=len(updated_papers),
    )


def count_total_chunks(config: AppConfig) -> int | None:
    """Best-effort total chunk count in the collection (None if Chroma unavailable)."""
    try:
        client, collection = open_chroma_collection(config.chroma_dir, config.chroma.collection)
        try:
            return int(collection.count())
        finally:
            close_chroma_client(client)
    except Exception as exc:  # noqa: BLE001 - status recording must never break indexing
        logger.warning("index.status_count_failed", error=str(exc))
        return None


def record_index_status(
    config: AppConfig,
    *,
    command: str,
    duration_seconds: float,
    total_chunks: int | None,
    mode: dict[str, Any],
    result: dict[str, Any],
    max_history: int = 25,
) -> dict[str, Any]:
    """Prepend a finished update's outcome to the index-status history (newest first).

    The MCP service reads this file so an AI assistant can see when the library
    last changed and what the update did, without restart or in-memory coupling.
    """
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "command": command,
        "duration_seconds": round(duration_seconds, 3),
        "total_chunks": total_chunks,
        "mode": mode,
        "result": result,
    }

    path = config.index_status_path
    history: list[dict[str, Any]] = []
    try:
        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                history = [item for item in data if isinstance(item, dict)]
            elif isinstance(data, dict):
                history = [data]
    except (OSError, json.JSONDecodeError):
        history = []

    history.insert(0, record)
    del history[max_history:]
    save_json_atomic(path, history)
    return record


def load_index_status(config: AppConfig, *, limit: int = 1) -> list[dict[str, Any]]:
    """Return the most recent ``limit`` index-status records (newest first).

    Empty list when no update has been recorded yet or the file is unreadable.
    """
    path = config.index_status_path
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return []
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        return []
    return [item for item in data if isinstance(item, dict)][:limit]
