from __future__ import annotations

import json
import logging
import re
import sys
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from http import HTTPStatus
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
        parts.append(concise(data["error"]))
    line = "  ".join(str(p) for p in parts if p)
    callback(_redact("".join(c if c.isprintable() else " " for c in line)[:400]))
    return False


def _redact(text):
    return re.sub(r"(?i)(?<!--no-)\bBearer +[A-Za-z0-9._~+/=-]+", "Bearer [redacted]", text)


def concise(value: object) -> str:
    """Keep the useful message even if the SDK has already rendered a traceback."""
    text = str(value)
    if "Traceback (most recent call last)" in text:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        text = lines[-1] if lines and "Traceback" not in lines[-1] else "Operation failed"
    return _redact(" ".join(text.split()))[:320]


def _status(record):
    if record.name == "uvicorn.access" and isinstance(record.args, tuple) and len(record.args) == 5:
        return int(record.args[-1])
    return None


def _closed_stream(record):
    return (
        record.name == "mcp.server.streamable_http"
        and record.msg in ("Error in standalone SSE writer", "Error in SSE writer")
        and record.exc_info
        and type(record.exc_info[1]).__name__ == "ClosedResourceError"
    )


def _level(record):
    # Uvicorn uses INFO even for failed requests. Classify before filtering.
    status = _status(record)
    if status is not None:
        if status >= 500:
            return logging.ERROR
        return logging.WARNING if status >= 400 else logging.DEBUG
    if _closed_stream(record):
        return logging.INFO
    if record.levelno == logging.INFO:
        if record.name == "uvicorn.error" and not record.getMessage().startswith(
            "Uvicorn running on"
        ):
            return logging.DEBUG
        if isinstance(record.msg, dict) and record.msg.get("event") in {
            "retrieval.hot_reload",
            "index.skip_existing",
            "index.skip_current_stat",
            "index.skip_current_sha256",
        }:
            return logging.DEBUG
    return record.levelno


def _proactor_reset(record):
    # Match only Windows socket teardown. A reset while processing a request
    # can indicate a real failure and must still be visible.
    if record.name != "asyncio" or not record.exc_info:
        return False
    exc = record.exc_info[1]
    return (
        isinstance(exc, ConnectionResetError)
        and getattr(exc, "winerror", None) == 10054
        and "_ProactorBasePipeTransport._call_connection_lost" in record.getMessage()
    )


def _server_console(record, minimum):
    if _proactor_reset(record):
        return minimum == logging.DEBUG
    if _level(record) < minimum:
        return False
    if minimum > logging.DEBUG and record.levelno == logging.INFO and isinstance(record.msg, dict):
        event = record.msg.get("event", "")
        return event == "index.completed" or not event.startswith(
            ("index.", "metadata.", "retrieval.", "dedup.")
        )
    return True


def _summary(data):
    event = data["event"]
    if event == "http.request" and "status" in data:
        status = data["status"]
        try:
            phrase = HTTPStatus(status).phrase
        except ValueError:
            phrase = ""
        return f"{data['method']} {data['path']}  {status} {phrase}  {data['peer']}"
    if event == "mcp.tool_complete":
        return f"{data['tool']} completed in {data['duration_ms']} ms"
    if event == "mcp.tool_failed":
        return f"{data['tool']} failed ({data['error']})"
    if event == "index.completed":
        if data.get("update_metadata_only"):
            return f"Metadata refresh completed in {data['duration_ms']} ms"
        return f"Import complete. Indexed {data['indexed_files']}, skipped {data['skipped_files']} ({data['duration_ms']} ms)"
    if event == "server.start":
        return f"Starting {data['transport']} service"
    if event == "server.failed":
        return f"Service failed. {data['error']}"
    if event == "server.stop":
        return "Service stopped"
    if event == "mcp.stream_closed":
        return "SSE stream closed during write"
    if event == "server.ready":
        return "Ready for connections"
    detail = data.get("error") or data.get("exception")
    if detail:
        context = data.get("file") or data.get("provider") or ""
        label = f"{event} {context}".strip()
        return f"{label} — {detail}"
    return event


class EventFormatter(logging.Formatter):
    def __init__(self, config: AppConfig, *, as_json: bool, compact: bool = False):
        super().__init__()
        self.as_json = as_json
        self.compact = compact
        self.debug = config.logging.level.upper() == "DEBUG"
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
        if _proactor_reset(record):
            data = {"event": "asyncio.connection_reset", "winerror": 10054}
        elif _closed_stream(record):
            data = {"event": "mcp.stream_closed"}
        elif _status(record) is not None:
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
        elif record.name == "uvicorn.error" and record.getMessage().startswith(
            "Uvicorn running on"
        ):
            data = {"event": "server.ready"}
        else:
            message = record.getMessage()
            if record.name == "asyncio" and record.exc_info:
                message = message.partition("\n")[0]
            data = {"event": message}
        for key in ("exc_info", "stack_info", "traceback", "stack", "exc_text"):
            data.pop(key, None)
        for key in ("event", "error", "exception"):
            if key in data:
                data[key] = concise(data[key])
        if record.exc_info and record.exc_info[1] is not None and not _closed_stream(record):
            exc = record.exc_info[1]
            data["exception"] = concise(f"{type(exc).__name__}: {exc}").rstrip(": ")
        ts = stamp.isoformat(timespec="milliseconds")
        level = logging.getLevelName(_level(record))
        if self.compact:
            line = f"{ts} {level:<7} {concise(_summary(data))}"
            if _proactor_reset(record) and self.debug:
                return (
                    f"{ts} {level:<7} {concise(record.getMessage().splitlines()[0])}\n"
                    + _redact(self.formatException(record.exc_info))
                )
            return line
        if self.as_json:
            line = json.dumps(
                dict(timestamp=ts, level=level.lower(), logger=record.name, **data),
                ensure_ascii=False,
                default=str,
            )
        else:
            event = data.pop("event")
            fields = " ".join(f"{k}={v}" for k, v in data.items())
            line = f"{ts} {level} {record.name} {event} {fields}".rstrip()
        return _redact(line)


def _targets():
    return [logging.getLogger(name) for name in ("rag_paper", "uvicorn", "mcp")]


def configure_logging(config: AppConfig, *, serving=False) -> None:
    level = getattr(logging, config.logging.level.upper(), logging.INFO)
    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(
        EventFormatter(config, as_json=config.logging.json_format, compact=serving)
    )
    console.addFilter(_console_filter)
    if serving:
        console.addFilter(lambda record: _server_console(record, level))
    else:
        console.setLevel(level)
    for target in _targets():
        target.handlers.clear()
        target.addHandler(console)
        target.propagate = False
        target.setLevel(max(logging.WARNING, level) if target.name == "mcp" else level)
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)


@contextmanager
def _asyncio_logs(handlers):
    # asyncio normally propagates to the SDK's Rich root handler, which
    # independently renders tracebacks. Route it only while serve is running.
    target = logging.getLogger("asyncio")
    previous = target.handlers, target.level, target.propagate
    target.handlers = list(handlers)
    target.propagate = False
    target.setLevel(logging.WARNING)
    try:
        yield
    finally:
        target.handlers, level, target.propagate = previous
        target.setLevel(level)


@contextmanager
def server_logging(config: AppConfig):
    """Only the library owner opens the rotating file, including in stdio mode."""
    configure_logging(config, serving=True)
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
        file_level = min(levels[0], logging.INFO)
        handler.addFilter(lambda record: _level(record) >= file_level)
        for target in targets:
            target.setLevel(logging.WARNING if target.name == "mcp" else file_level)
            target.addHandler(handler)
        logger.info("server.start", transport=config.mcp.transport)
        if config.mcp.endpoint_url and config.mcp.access_mode != "loopback":
            if not config.mcp.bearer_token_env:
                logger.warning("Authentication disabled. Only IP rules restrict remote access.")
            if not config.mcp.tls_certfile:
                logger.warning("Plain HTTP. Use TLS or an encrypted tunnel for remote access.")
        with _asyncio_logs(logging.getLogger("rag_paper").handlers):
            yield
    except click.ClickException:
        raise
    except Exception as exc:
        message = concise(f"{type(exc).__name__}: {exc}")
        logger.error("server.failed", error=message)
        raise click.ClickException(message) from None
    finally:
        logger.info("server.stop")
        for target, level in zip(targets, levels):
            target.removeHandler(handler)
            target.setLevel(level)
        handler.close()
        configure_logging(config)
