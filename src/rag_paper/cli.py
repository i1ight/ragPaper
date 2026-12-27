from __future__ import annotations

import json
import locale
from datetime import datetime, timezone, tzinfo
from pathlib import Path
from typing import Any, Literal, cast
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import click
import yaml
from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

from rag_paper import __version__
from rag_paper.admin_jobs import submit
from rag_paper.citation_graph import CitationGraphSummary
from rag_paper.config import AppConfig, load_config, write_default_config
from rag_paper.dedup import DedupSummary
from rag_paper.enrichment import EnrichmentSummary
from rag_paper.indexer import (
    IndexPlan,
    SkipMarkerHit,
    RootPlanSummary,
    IndexSummary,
    RefreshSummary,
    IndexProgress,
)
from rag_paper.inspection import (
    IndexedPaperDetail,
    IndexedPaperSummary,
    IndexedLibrarySummary,
)
from rag_paper.logging import configure_logging, concise
from rag_paper.mcp_server import run_mcp_server
from rag_paper.progress import index_display
from rag_paper.network import AccessPolicy

console = Console()
McpTransport = Literal["stdio", "sse", "streamable-http"]


def load_app_config(config_path: str | None) -> AppConfig:
    if config_path is None:
        paths = [p for p in ("config.yaml", "config.yml", "config.json") if Path(p).exists()]
        if len(paths) > 1:
            raise click.ClickException("Multiple config files found. Select one with --config.")
        config_path = paths[0] if paths else None
    config = load_config(config_path) if config_path is not None else AppConfig()
    configure_logging(config)
    return config


config_option = click.option(
    "--config",
    "config_path",
    default=None,
    help="Defaults to config.yaml, config.yml or config.json.",
)


@click.group()
def cli() -> None:
    """Local PDF paper indexing and MCP retrieval service."""


@cli.command("library")
@click.argument(
    "action",
    type=click.Choice(
        [
            "quality",
            "reparse",
            "migrate",
            "audit",
            "retry",
            "reviews",
            "approve",
            "reject",
            "lock",
            "export",
        ]
    ),
)
@config_option
@click.option("--apply", is_flag=True, help="Apply reparse or migration changes (default preview)")
@click.option("--review-id", type=int)
@click.option("--paper-id", help="Paper SHA-256 or unique prefix (at least 8 characters).")
@click.option("--limit", type=click.IntRange(min=1), help="Maximum papers for quality or reparse.")
@click.option(
    "--offset", type=click.IntRange(min=0), default=0, help="Skip papers in SHA-256 order."
)
@click.option(
    "--fields",
    default="",
    help="Comma-separated reparse or lock fields. Empty unlocks all for lock.",
)
@click.option("--output", type=click.Path(path_type=Path))
def library_command(action, config_path, apply, review_id, paper_id, fields, output, limit, offset):
    """Manage SQLite records, synchronize Chroma and resolve agent reviews."""
    config = load_app_config(config_path)
    if action == "export" and not output:
        raise click.UsageError("Provide --output for a new JSON file")
    options = {}
    if action in {"quality", "reparse"}:
        if output and (output.exists() or not output.parent.is_dir()):
            raise click.UsageError("Provide a new output file in an existing directory")
        if paper_id and (offset or limit):
            raise click.UsageError("Use --paper-id or --limit/--offset separately")
        options = dict(paper_id=paper_id, limit=limit, offset=offset)
        if action == "reparse":
            options.update(apply=apply, fields=fields)
        elif apply or fields:
            raise click.UsageError("quality is read-only and checks all fields")
    elif action == "migrate":
        options = dict(apply=apply)
    elif action in {"approve", "reject", "lock", "retry"}:
        options = dict(review_id=review_id, paper_id=paper_id, fields=fields)
    result = submit(config, dict(action=action, options=options))
    if output and action in {"export", "quality", "reparse"}:
        # Only the calling CLI can choose a destination on its filesystem.
        try:
            with output.open("x", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
        except OSError as exc:
            raise click.ClickException(str(exc)) from exc
        result = {
            "exported": str(output),
            **(
                {}
                if action == "export"
                else {"checked": result["checked"], "counts": result["counts"]}
            ),
        }
    click.echo(json.dumps(result, ensure_ascii=False, indent=2))


@cli.command("init-config")
@click.option("--path", default="./config.yaml", show_default=True, help="Output config path.")
@click.option("--from-json", type=click.Path(exists=True, dir_okay=False))
def init_config(path: str, from_json: str | None) -> None:
    """Create a YAML or JSON configuration without overwriting an existing file."""
    try:
        written = write_default_config(path, load_config(from_json) if from_json else None)
    except FileExistsError as exc:
        raise click.ClickException(f"Config already exists: {path}") from exc
    console.print(f"Config written: {written}")


@cli.command("index")
@config_option
@click.option("--force", is_flag=True, help="Re-index all selected PDFs.")
@click.option("--file", "file_path", help="Index or refresh one PDF file.")
@click.option(
    "--skip-enrichment", is_flag=True, help="Skip external metadata lookups for this import only."
)
@click.option("--only-new", is_flag=True, help="Only index PDFs not present in the manifest.")
@click.option("--retry-failed", is_flag=True, help="Retry PDFs recorded in the index failure log.")
@click.option(
    "--update-metadata-only",
    is_flag=True,
    help="Refresh metadata from the SQLite catalog or legacy JSON. Reuse body embeddings.",
)
@click.option("--yes", is_flag=True, help="Start vectorization without interactive confirmation.")
@click.option(
    "--no-progress", is_flag=True, help="Disable the interactive progress and scrolling log panel."
)
@click.option(
    "--max-files", default=None, type=click.IntRange(min=0), help="Maximum PDFs to vectorize."
)
def index(
    config_path: str | None,
    force: bool,
    file_path: str | None,
    only_new: bool,
    skip_enrichment: bool,
    retry_failed: bool,
    update_metadata_only: bool,
    no_progress: bool,
    yes: bool,
    max_files: int | None,
) -> None:
    """Import PDFs through the running local server, or directly when offline."""
    progress_console = Console(stderr=True)
    show_progress = not no_progress
    config = load_app_config(config_path)

    def prompt(kind, data):
        if kind == "plan":
            _confirm_index_plan(
                IndexPlan(data["total_files"], tuple(RootPlanSummary(**v) for v in data["roots"]))
            )
        elif kind == "markers":
            hits = tuple(SkipMarkerHit(**v) for v in data)
            if yes or config.indexing.assume_yes:
                _ack_skip_markers(hits)
            else:
                _confirm_skip_markers(hits)
        else:
            raise click.ClickException("Unexpected server prompt")
        return True

    options = dict(
        force=force,
        only_new=only_new,
        skip_enrichment=skip_enrichment,
        retry_failed=retry_failed,
        max_files=max_files,
        update_metadata_only=update_metadata_only,
        file_path=str(Path(file_path).expanduser().resolve()) if file_path else None,
    )
    with index_display(progress_console, show_progress) as progress:
        result = submit(
            config,
            dict(
                action="index",
                yes=yes or config.indexing.assume_yes,
                options=options,
                live=progress is not None,
            ),
            prompt=prompt,
            progress=(lambda data: progress(IndexProgress(**data))) if progress else None,
        )
    if update_metadata_only:
        summary = RefreshSummary(**result)
        table = Table(title="Index Metadata Refresh Summary")
        table.add_column("Metric")
        table.add_column("Value", justify="right")
        table.add_row("Papers updated", str(summary.papers))
        table.add_row("Chunks updated", str(summary.chunks_updated))
        table.add_row("Papers skipped (no metadata)", str(summary.skipped_papers))
        console.print(table)
        return
    summary = IndexSummary(**result)
    table = Table(
        title="[bold cyan]rag-paper[/]  /  Index Summary",
        title_justify="left",
        box=box.ROUNDED,
        border_style="cyan",
        header_style="bold",
        show_header=False,
    )
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Indexed files", Text(str(summary.indexed_files), style="bold green"))
    table.add_row("Skipped files", str(summary.skipped_files))
    table.add_row("Chunks", Text(str(summary.chunks), style="bold magenta"))
    table.add_row("Duplicate files", str(summary.duplicate_files))
    table.add_row("Enriched metadata files", str(summary.enriched_metadata_files))
    table.add_row("Failed metadata files", str(summary.failed_metadata_files))
    table.add_section()
    table.add_row("Chroma dir", Text(str(config.chroma_dir)))
    table.add_row("Collection", config.chroma.collection)
    console.print(table)


@cli.command("list-indexed-papers")
@config_option
@click.option("--compact", is_flag=True, help="Show short paper IDs and titles without paths.")
@click.option(
    "--limit",
    default=10,
    show_default=True,
    type=click.IntRange(min=0),
    help="Maximum papers to show.",
)
def list_indexed_papers(config_path: str | None, limit: int | None, compact: bool) -> None:
    """Show papers currently stored in local Chroma."""
    config = load_app_config(config_path)
    data = submit(config, dict(action="list", options=dict(limit=limit)))
    data["papers"] = [IndexedPaperSummary(**row) for row in data["papers"]]
    summary = IndexedLibrarySummary(**data)

    if compact:
        table = Table(
            title=f"[bold cyan]rag-paper[/]  /  {summary.paper_count} files  ·  {summary.chunk_count} chunks",
            title_justify="left",
            box=box.SIMPLE_HEAD,
            header_style="bold",
            border_style="cyan",
            expand=True,
        )
        table.add_column("Paper ID", style="bright_cyan", no_wrap=True)
        table.add_column("Title", ratio=1, overflow="fold")
        table.add_column("Chunks", justify="right", style="bright_magenta")
        for paper in summary.papers:
            table.add_row(
                paper.paper_id[:10] or "legacy",
                Text(paper.title or paper.file_name),
                str(paper.chunk_count),
            )
        console.print(table)
        return
    table = Table(
        title=(
            f"Indexed Papers (showing {summary.shown_count} of "
            f"{summary.paper_count} papers, {summary.chunk_count} chunks)"
        ),
        show_lines=False,
    )
    table.add_column("#", justify="right", no_wrap=True, width=4)
    table.add_column("Title / File", overflow="fold", ratio=4)
    table.add_column("Year", justify="right", no_wrap=True, width=6)
    table.add_column("Chunks", justify="right", no_wrap=True, width=7)
    table.add_column("DOI", overflow="fold", ratio=2)
    table.add_column("Source", overflow="fold", ratio=3)

    for index, paper in enumerate(summary.papers, start=1):
        title = paper.title or paper.file_name
        table.add_row(
            str(index),
            title,
            str(paper.year or ""),
            str(paper.chunk_count),
            paper.doi,
            paper.source_path,
        )
    console.print(table)


@cli.command("show-indexed-paper")
@click.argument("selector")
@config_option
@click.option(
    "--limit",
    default=10,
    show_default=True,
    type=click.IntRange(min=1),
    help="Maximum matching papers to show.",
)
@click.option("--all-chunks", is_flag=True, help="Show all chunk IDs instead of the first 5.")
def show_indexed_paper(
    selector: str,
    config_path: str | None,
    limit: int,
    all_chunks: bool,
) -> None:
    """Show detailed Chroma metadata for matching indexed papers."""
    config = load_app_config(config_path)
    rows = submit(config, dict(action="show", options=dict(selector=selector, limit=limit)))
    details = [IndexedPaperDetail(**row) for row in rows]
    if not details:
        raise click.ClickException(f"Indexed paper not found: {selector}")
    for detail in details:
        _print_indexed_paper_detail(detail, config, show_all_chunks=all_chunks)


@cli.command("delete-indexed-paper")
@click.argument("selector")
@config_option
@click.option(
    "--limit",
    default=10,
    show_default=True,
    type=click.IntRange(min=1),
    help="Maximum matching papers to delete.",
)
@click.option("--yes", is_flag=True, help="Delete without interactive confirmation.")
def delete_indexed_paper_command(
    selector: str,
    config_path: str | None,
    limit: int,
    yes: bool,
) -> None:
    """Delete matching indexed papers from local Chroma."""
    config = load_app_config(config_path)

    def prompt(kind, data):
        details = [IndexedPaperDetail(**item) for item in data]
        _print_delete_plan(details)
        selected = details if yes or config.indexing.assume_yes else _confirm_each_delete(details)
        return [d.source_path for d in selected]

    summary = submit(
        config, dict(action="delete", options=dict(selector=selector, limit=limit)), prompt=prompt
    )
    if not summary:
        console.print("No indexed papers selected for deletion.")
        return
    table = Table(title="Delete Indexed Papers Summary")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Deleted papers", str(summary["deleted_papers"]))
    table.add_row("Deleted chunks", str(summary["deleted_chunks"]))
    table.add_row("Chroma dir", str(config.chroma_dir))
    table.add_row("Collection", config.chroma.collection)
    console.print(table)
    if summary["deleted_papers"]:
        console.print(
            "[bold yellow]Citation graph may now be stale. "
            "Run `rag-paper build-citation-graph` to refresh it.[/bold yellow]"
        )


@cli.command("dedupe-papers")
@config_option
@click.option("--file", "file_path", help="Check one PDF file against the configured set.")
@click.option(
    "--max-files", default=None, type=click.IntRange(min=0), help="Maximum PDFs to check."
)
def dedupe_papers(
    config_path: str | None,
    file_path: str | None,
    max_files: int | None,
) -> None:
    """Build a duplicate-paper report."""
    config = load_app_config(config_path)
    options = dict(
        file_path=str(Path(file_path).expanduser().resolve()) if file_path else None,
        max_files=max_files,
    )
    summary = DedupSummary(**submit(config, dict(action="dedup", options=options)))

    table = Table(title="Dedup Summary")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Checked files", str(summary.checked_files))
    table.add_row("Duplicate pairs", str(summary.duplicate_pairs))
    table.add_row("Skipped files", str(summary.skipped_files))
    table.add_row("Report path", summary.report_path)
    console.print(table)


@cli.command("build-citation-graph")
@config_option
def build_citation_graph_command(config_path: str | None) -> None:
    """Build a local citation graph JSON file from enriched metadata."""
    config = load_app_config(config_path)
    summary = CitationGraphSummary(**submit(config, dict(action="graph")))

    table = Table(title="Citation Graph Summary")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Nodes", str(summary.nodes))
    table.add_row("Edges", str(summary.edges))
    table.add_row("Path", summary.path)
    table.add_row("Mermaid path", summary.mermaid_path)
    console.print(table)


@cli.command("enrich-metadata")
@config_option
@click.option("--force", is_flag=True, help="Refresh metadata even when DOI already exists.")
@click.option(
    "--reverify",
    is_flag=True,
    help="Re-check DOIs already in metadata and replace any whose title no longer matches.",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Classify every PDF and report, but write nothing (no metadata, no Chroma).",
)
@click.option("--file", "file_path", help="Enrich one PDF file.")
@click.option("--yes", is_flag=True, help="Start enrichment without interactive confirmation.")
@click.option(
    "--max-files", default=None, type=click.IntRange(min=0), help="Maximum PDFs to enrich."
)
def enrich_metadata_command(
    config_path: str | None,
    force: bool,
    reverify: bool,
    dry_run: bool,
    file_path: str | None,
    yes: bool,
    max_files: int | None,
) -> None:
    """Fetch DOI and bibliographic metadata for PDFs."""
    config = load_app_config(config_path)

    def prompt(kind, count):
        _confirm_enrichment_plan(count)
        return True

    options = dict(
        file_path=str(Path(file_path).expanduser().resolve()) if file_path else None,
        max_files=max_files,
        force=force,
        reverify=reverify,
        dry_run=dry_run,
    )
    summary = EnrichmentSummary(
        **submit(config, dict(action="enrich", yes=yes, options=options), prompt=prompt)
    )
    table = Table(title="Metadata Enrichment Summary")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Checked files", str(summary.checked_files))
    table.add_row("Updated files", str(summary.updated_files))
    table.add_row("Low-confidence (review queue)", str(summary.low_confidence_files))
    table.add_row("Cleared files", str(summary.cleared_files))
    table.add_row("Skipped files", str(summary.skipped_files))
    table.add_row("Failed files", str(summary.failed_files))
    table.add_row("Metadata path", str(config.metadata_path))
    if summary.review_path:
        table.add_row("Review queue", summary.review_path)
    console.print(table)
    if summary.low_confidence_files:
        console.print(
            "[bold yellow]Low-confidence matches were queued, not written. Review "
            f"{summary.review_path} and accept by hand if correct.[/bold yellow]"
        )


def _service_table(config: AppConfig) -> Table:
    mcp = config.mcp
    table = Table(
        title=f"[bold cyan]rag-paper[/]  v{__version__}  /  MCP Service",
        title_justify="left",
        box=box.ROUNDED,
        border_style="cyan",
        show_header=False,
        padding=(0, 1),
    )
    table.add_column(style="bold", no_wrap=True)
    table.add_column(overflow="fold")
    table.add_row("Transport", mcp.transport)
    if mcp.endpoint_url:
        table.add_row("Endpoint", Text(mcp.endpoint_url, style="bold cyan"))
        table.add_row("IP policy", mcp.access_mode)
        table.add_row(
            "Authentication",
            Text("Bearer on", style="green")
            if mcp.bearer_token_env
            else Text("Bearer off", style="yellow"),
        )
    table.add_row("Local imports", "rag-paper index (same OS account)")
    table.add_section()
    provider = config.embedding.provider
    model = config.ollama.model if provider == "ollama" else config.embedding.openai.model
    table.add_row("Embedding", Text(f"{provider} / {model}"))
    table.add_row("Reranker", Text(config.reranker.model if config.reranker.enabled else "off"))
    table.add_row("Collection", Text(config.chroma.collection))
    for root in config.paper_dirs:
        table.add_row("Paper root", Text(str(root)))
    table.add_row("Chroma dir", Text(str(config.chroma_dir)))
    table.add_section()
    table.add_row("Log level", Text(config.logging.level.upper()))
    table.add_row("Server log", Text(str(Path(config.logging.server_path).expanduser().resolve())))
    return table


@cli.command("serve")
@config_option
@click.option(
    "--transport",
    type=click.Choice(["stdio", "sse", "streamable-http"]),
    default=None,
    help="Override mcp.transport for this run.",
)
@click.option(
    "--no-rerank",
    is_flag=True,
    help="Disable the reranker for this run (it is on by default).",
)
@click.option(
    "--no-bearer", is_flag=True, help="Disable Bearer authentication for this loopback-only run."
)
@click.option(
    "--debug",
    is_flag=True,
    help="Show debug logs for this run, including Windows connection-reset tracebacks.",
)
def serve(
    config_path: str | None, transport: str | None, no_rerank: bool, no_bearer: bool, debug: bool
) -> None:
    """Start MCP. Bearer authentication is optional and disabled by default."""
    try:
        config = load_app_config(config_path)
        if transport is not None:
            config.mcp.transport = cast(McpTransport, transport)
        if no_rerank:
            config.reranker.enabled = False
        mcp = config.mcp
        if no_bearer:
            if mcp.access_mode != "loopback" or mcp.transport == "stdio":
                raise click.UsageError("--no-bearer requires loopback HTTP or SSE")
            mcp.bearer_token_env = None
        if mcp.endpoint_url:
            AccessPolicy(mcp)
        if debug:
            config.logging.level = "DEBUG"
        Console(stderr=True).print(_service_table(config))
        run_mcp_server(config)
    except KeyboardInterrupt:
        # Uvicorn re-raises SIGINT after its graceful shutdown.
        return
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        location = f" at line {mark.line + 1}" if mark else ""
        raise click.ClickException(f"Invalid YAML configuration{location}") from None
    except (ValueError, OSError) as exc:
        raise click.ClickException(concise(exc)) from None


@cli.command("search")
@click.argument("query")
@config_option
@click.option("--top-k", default=None, type=int)
@click.option("--author", default=None)
@click.option("--year", default=None, type=int)
@click.option("--tag", default=None)
@click.option("--file-name", default=None)
def search(
    query: str,
    config_path: str | None,
    top_k: int | None,
    author: str | None,
    year: int | None,
    tag: str | None,
    file_name: str | None,
) -> None:
    """Run a local hybrid search without starting MCP."""
    config = load_app_config(config_path)
    options = dict(query=query, top_k=top_k, author=author, year=year, tag=tag, file_name=file_name)
    for item in submit(config, dict(action="search", options=options)):
        _print_search_result(item)


def _print_search_result(item: dict[str, Any]) -> None:
    metadata = item["metadata"]
    title = metadata.get("title") or metadata.get("file_name") or item["chunk_id"]
    console.print(f"\n[bold]{title}[/bold]")
    if item.get("exact_match"):
        console.print(f"exact_match={item['exact_match']}")
    console.print(
        f"chunk_id={item['chunk_id']} score={item['score']:.4f} "
        f"vector={item.get('vector_score')} bm25={item.get('bm25_score')}"
    )
    console.print(str(Path(metadata.get("source_path", ""))))
    text = item["text"].replace("\n", " ")
    console.print(text[:800] + ("..." if len(text) > 800 else ""))


def _print_indexed_paper_detail(
    detail: IndexedPaperDetail,
    config: AppConfig,
    *,
    show_all_chunks: bool = False,
) -> None:
    summary = Table(title="Indexed Paper")
    summary.add_column("Field", no_wrap=True)
    summary.add_column("Value", overflow="fold")
    summary.add_row("Title", detail.title or detail.file_name)
    summary.add_row("File", detail.file_name)
    summary.add_row("Source path", detail.source_path)
    summary.add_row("Authors", detail.authors)
    summary.add_row("Year", str(detail.year or ""))
    summary.add_row("DOI", detail.doi)
    summary.add_row("Chunks", str(detail.chunk_count))
    console.print(summary)

    metadata = Table(title="Metadata")
    metadata.add_column("Key", no_wrap=True)
    metadata.add_column("Value", overflow="fold")
    for key in sorted(detail.metadata):
        metadata.add_row(key, _format_metadata_value(key, detail.metadata[key], config))
    console.print(metadata)

    chunks = Table(title="Chunk IDs")
    chunks.add_column("#", justify="right", no_wrap=True, width=4)
    chunks.add_column("Chunk ID", overflow="fold")
    visible_chunk_ids = detail.chunk_ids if show_all_chunks else detail.chunk_ids[:5]
    for index, chunk_id in enumerate(visible_chunk_ids, start=1):
        chunks.add_row(str(index), chunk_id)
    hidden_count = len(detail.chunk_ids) - len(visible_chunk_ids)
    if hidden_count > 0:
        chunks.add_section()
        chunks.add_row("", f"{hidden_count} more hidden; rerun with --all-chunks to show all.")
    console.print(chunks)


def _print_delete_plan(details: list[IndexedPaperDetail]) -> None:
    table = Table(title="Delete Indexed Papers Plan")
    table.add_column("#", justify="right", no_wrap=True, width=4)
    table.add_column("Title / File", overflow="fold", ratio=4)
    table.add_column("Chunks", justify="right", no_wrap=True, width=7)
    table.add_column("DOI", overflow="fold", ratio=2)
    table.add_column("Source", overflow="fold", ratio=3)
    for index, detail in enumerate(details, start=1):
        table.add_row(
            str(index),
            detail.title or detail.file_name,
            str(detail.chunk_count),
            detail.doi,
            detail.source_path,
        )
    console.print(table)


def _confirm_each_delete(details: list[IndexedPaperDetail]) -> list[IndexedPaperDetail]:
    confirmed: list[IndexedPaperDetail] = []
    for detail in details:
        title = detail.title or detail.file_name
        console.print(f"\n[bold yellow]Candidate:[/bold yellow] {title}")
        console.print(f"Source: {detail.source_path}")
        if detail.doi:
            console.print(f"DOI: {detail.doi}")
        console.print(f"Chunks: {detail.chunk_count}")
        if click.confirm("Delete this indexed paper from Chroma?", default=False):
            confirmed.append(detail)
    return confirmed


def _format_metadata_value(key: str, value: Any, config: AppConfig) -> str:
    if key == "metadata_enriched_at" and isinstance(value, str):
        return _format_datetime_value(
            value,
            timezone_name=config.display.datetime_timezone,
            datetime_format=config.display.datetime_format,
        )
    return str(value)


def _format_datetime_value(
    value: str,
    *,
    timezone_name: str,
    datetime_format: str,
) -> str:
    parsed = _parse_datetime(value)
    if parsed is None:
        return value

    display_timezone = _resolve_display_timezone(timezone_name)
    display_format = datetime_format.strip() or _default_datetime_format()
    return parsed.astimezone(display_timezone).strftime(display_format)


def _parse_datetime(value: str) -> datetime | None:
    normalized = value.strip()
    if not normalized:
        return None
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _resolve_display_timezone(timezone_name: str) -> tzinfo:
    normalized = timezone_name.strip()
    if not normalized or normalized.lower() in {"local", "system"}:
        return datetime.now().astimezone().tzinfo or timezone.utc
    if normalized.upper() == "UTC":
        return timezone.utc
    try:
        return ZoneInfo(normalized)
    except ZoneInfoNotFoundError as exc:
        raise click.ClickException(f"Unknown display timezone: {timezone_name}") from exc


def _default_datetime_format() -> str:
    try:
        locale.setlocale(locale.LC_TIME, "")
    except locale.Error:
        pass
    return "%c"


def _confirm_index_plan(plan: IndexPlan) -> None:
    table = Table(title="Index Plan")
    table.add_column("Paper root")
    table.add_column("PDFs to vectorize", justify="right")
    for root in plan.roots:
        table.add_row(root.root_path, str(root.files))
    if not plan.roots:
        table.add_row("-", "0")
    table.add_section()
    table.add_row("Total", str(plan.total_files))
    console.print(table)

    if plan.total_files == 0:
        console.print("No PDFs need vectorization.")
        return
    click.confirm("Start vectorization?", abort=True)


def _print_skip_marker_warning(hits: tuple[SkipMarkerHit, ...]) -> None:
    table = Table(title="[bold yellow]Skip Marker Detected[/bold yellow]")
    table.add_column("Marker", no_wrap=True)
    table.add_column("Directory", overflow="fold")
    table.add_column("Marker path", overflow="fold")
    table.add_column("Configured root", overflow="fold")
    for hit in hits:
        table.add_row(
            f"[bold yellow]{hit.marker}[/bold yellow]",
            str(hit.directory),
            str(hit.marker_path),
            str(hit.root_path or ""),
        )
    console.print(table)


def _confirm_skip_markers(hits: tuple[SkipMarkerHit, ...]) -> None:
    _print_skip_marker_warning(hits)
    click.confirm("Skip marker was detected. Continue indexing anyway?", abort=True)


def _ack_skip_markers(hits: tuple[SkipMarkerHit, ...]) -> None:
    _print_skip_marker_warning(hits)
    console.print(
        "[bold yellow]Continuing because --yes or indexing.assume_yes is set.[/bold yellow]"
    )


def _confirm_enrichment_plan(total_files: int) -> None:
    table = Table(title="Metadata Enrichment Plan")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("PDFs to enrich", str(total_files))
    console.print(table)

    if total_files == 0:
        console.print("No PDFs need metadata enrichment.")
        return
    click.confirm("Start metadata enrichment?", abort=True)


if __name__ == "__main__":
    cli()
