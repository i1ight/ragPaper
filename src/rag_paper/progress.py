"""Terminal rendering for index events. Library callers do not depend on a terminal."""

from __future__ import annotations

import time
from contextlib import ExitStack, contextmanager

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

from rag_paper.indexer import INDEX_LOG_ROWS, IndexProgress


def index_panel(event: IndexProgress, elapsed: float) -> Panel:
    grid = Table.grid(expand=True, padding=(0, 1))
    grid.add_column(no_wrap=True, style="bold")
    grid.add_column(ratio=1, no_wrap=True, overflow="ellipsis")
    grid.add_column(justify="right", no_wrap=True)
    grid.add_column(justify="right", no_wrap=True)

    def meter(label: str, done: int, total: int, color: str) -> None:
        grid.add_row(
            label,
            ProgressBar(
                total=total,
                completed=done,
                style="bright_black",
                complete_style=color,
                finished_style="green",
            ),
            Text(f"{done} / {total}", style=color),
            f"{100 * done // total:3d}%",
        )

    phase = event.stage if event.stage in ("Syncing", "Metadata") and not event.chunks else "PDFs"
    if event.total:
        meter(phase, event.processed, event.total, "bright_cyan")
    else:
        grid.add_row(phase, "No pending files", "", "")
    if event.chunks:
        meter("Chunks", event.embedded, event.chunks, "bright_magenta")
    else:
        # Reserve the second bar even when switching from embedding to metadata.
        grid.add_row("", "", "", "")
    minutes, seconds = divmod(int(elapsed), 60)
    grid.add_row(
        Text(event.stage, style="bold cyan"),
        Text(" ".join(event.file_name.splitlines()), no_wrap=True, overflow="ellipsis"),
        "",
        f"{minutes:02}:{seconds:02}",
    )
    tail = event.log_lines[-INDEX_LOG_ROWS:]
    rows = [Text(" ") for _ in range(INDEX_LOG_ROWS - len(tail))]
    for line in tail:
        style = "yellow" if line.startswith(("WARNING", "ERROR")) else "dim"
        rows.append(
            Text(" ".join(line.splitlines()) or " ", style=style, no_wrap=True, overflow="ellipsis")
        )
    return Panel(
        Group(grid, *rows),
        title="[bold cyan]rag-paper[/]  /  Import",
        title_align="left",
        border_style="cyan",
        padding=(0, 1),
    )


@contextmanager
def index_display(console: Console, enabled: bool):
    """Start after confirmation, leave noninteractive logs and empty plans untouched."""
    if not enabled or not console.is_terminal or console.is_dumb_terminal:
        yield None
        return
    with ExitStack() as stack:
        started = time.monotonic()
        current = None

        def update(event: IndexProgress):
            nonlocal current, started
            first = current is None
            current = event
            if first:
                started = time.monotonic()
                stack.enter_context(
                    Live(
                        get_renderable=lambda: index_panel(current, time.monotonic() - started),
                        console=console,
                        transient=False,
                        refresh_per_second=8,
                        redirect_stdout=False,
                    )
                )

        yield update
