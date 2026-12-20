from __future__ import annotations

import logging
import sys

import structlog
from rich.console import Console
from rich.file_proxy import FileProxy

from rag_paper.config import AppConfig


def configure_logging(config: AppConfig, *, progress_console: Console | None = None) -> None:
    processors: list[object] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    if config.logging.json_format:
        processors.append(structlog.processors.JSONRenderer())
    else:
        processors.append(structlog.dev.ConsoleRenderer())

    logging.basicConfig(
        format="%(message)s",
        stream=sys.stderr,
        level=getattr(logging, config.logging.level.upper(), logging.INFO),
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    # Suppress the MCP library's request-processing INFO logs (e.g.
    # "Processing request of type ListPromptsRequest") which pollute stderr in
    # stdio mode and get surfaced as warnings by MCP Hub.
    logging.getLogger("mcp").setLevel(logging.WARNING)
    # Keep structured log lines above the live panel, even for loggers bound before Live starts.
    stream = (
        FileProxy(progress_console, sys.stderr)
        if progress_console and progress_console.is_terminal
        else sys.stderr
    )
    structlog.configure(
        logger_factory=structlog.PrintLoggerFactory(file=stream),
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, config.logging.level.upper(), logging.INFO)
        ),
        cache_logger_on_first_use=True,
    )


logger = structlog.get_logger("rag_paper")
