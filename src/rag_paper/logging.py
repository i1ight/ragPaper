from __future__ import annotations

import json
import logging
import re
import sys
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import click
import structlog

from rag_paper.config import AppConfig

# Keep the event structured until each handler selects its own representation.
logger = structlog.wrap_logger(
    logging.getLogger("rag_paper"),
    processors=[lambda _, method, event: ((event,), {})],
    wrapper_class=structlog.stdlib.BoundLogger,
)
_import_lines: ContextVar[Callable[[str], None] | None] = ContextVar("import_lines", default=None)


@contextmanager
def import_log_window(callback):
    """Scope the tail to one job, excluding concurrent MCP calls."""
    token = _import_lines.set(callback)
    try:
        yield
    finally:
        _import_lines.reset(token)


def _basename(value):
    return str(value).replace("\\", "/").rsplit("/", 1)[-1]


def _console_filter(record: logging.LogRecord) -> bool:
    callback = _import_lines.get()
    if callback is None or not isinstance(record.msg, dict):
        return True
    data = record.msg
    event = data["event"]
    if event == "metadata.title_similarity_below_threshold":
        event = f"title mismatch {data['similarity']} < {data['threshold']}"
    parts = [record.levelname, data.get("provider"), event]
    if "chunks" in data:
        parts.append(f"{data['chunks']} chunks")
    for key in ("file", "dir", "root"):
        if key in data:
            parts.append(_basename(data[key]))
    if "error" in data:
        parts.append(data["error"])
    line = "  ".join(str(p) for p in parts if p)
    callback(_redact("".join(c if c.isprintable() else " " for c in line)[:400]))
    return False


def _redact(text):
    return re.sub(r"(?i)\bBearer +[A-Za-z0-9._~+/=-]+", "Bearer [redacted]", text)


class EventFormatter(logging.Formatter):
    def __init__(self, config: AppConfig, *, as_json: bool):
        super().__init__()
        self.as_json = as_json
        name = (config.logging.timezone or config.display.datetime_timezone).strip()
        try:
            if name.lower() in ("local", "system", ""):
                self.zone = None
            else:
                self.zone = timezone.utc if name.upper() == "UTC" else ZoneInfo(name)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise click.ClickException(f"Unknown log timezone: {name}") from exc

    def format(self, record):
        # Resolve the local offset at the event time, including daylight saving changes.
        stamp = datetime.fromtimestamp(record.created, timezone.utc).astimezone(self.zone)
        if (
            record.name == "uvicorn.access"
            and isinstance(record.args, tuple)
            and len(record.args) == 5
        ):
            peer, method, target, version, status = record.args
            data = dict(
                event="http.request",
                peer=peer,
                method=method,
                path=target.partition("?")[0],
                http_version=version,
                status=status,
            )
        elif isinstance(record.msg, dict):
            data = dict(record.msg)
            for key in ("file", "dir", "manifest", "root"):
                if key in data:
                    data[key] = _basename(data[key])
            for key in ("query", "filters", "reference_title", "returned_title"):
                data.pop(key, None)
        else:
            data = {"event": record.getMessage()}
        if record.exc_info:
            data["exception"] = self.formatException(record.exc_info)
        ts = stamp.isoformat(timespec="milliseconds")
        if self.as_json:
            line = json.dumps(
                dict(timestamp=ts, level=record.levelname.lower(), logger=record.name, **data),
                ensure_ascii=False,
                default=str,
            )
        else:
            event = data.pop("event")
            fields = " ".join(f"{k}={v}" for k, v in data.items())
            line = f"{ts} {record.levelname} {record.name} {event} {fields}".rstrip()
        return _redact(line)


def _targets():
    return [logging.getLogger(name) for name in ("rag_paper", "uvicorn", "mcp")]


def configure_logging(config: AppConfig) -> None:
    level = getattr(logging, config.logging.level.upper(), logging.INFO)
    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(EventFormatter(config, as_json=config.logging.json_format))
    console.addFilter(_console_filter)
    console.setLevel(level)
    for target in _targets():
        target.handlers.clear()
        target.addHandler(console)
        target.propagate = False
        target.setLevel(max(logging.WARNING, level) if target.name == "mcp" else level)
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)


@contextmanager
def server_logging(config: AppConfig):
    """Only the library owner opens the rotating file, including in stdio mode."""
    configure_logging(config)
    cfg = config.logging
    path = Path(cfg.server_path).expanduser().resolve()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            path, maxBytes=cfg.max_bytes, backupCount=cfg.backup_count, encoding="utf-8"
        )
    except OSError as exc:
        raise click.ClickException(f"Cannot open server log {path}: {exc}") from exc
    targets = _targets()
    levels = [target.level for target in targets]
    try:
        handler.setFormatter(EventFormatter(config, as_json=True))
        for target in targets:
            if target.name != "mcp":
                target.setLevel(min(target.level, logging.INFO))
            target.addHandler(handler)
        logger.info("server.start", transport=config.mcp.transport)
        yield
    finally:
        logger.info("server.stop")
        for target, level in zip(targets, levels):
            target.removeHandler(handler)
            target.setLevel(level)
        handler.close()
