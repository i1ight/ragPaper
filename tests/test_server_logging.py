import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import click
import pytest

from rag_paper.config import AppConfig, load_config
from rag_paper.logging import EventFormatter, concise, logger, server_logging


def test_redaction_preserves_cli_option():
    message = "Use --no-bearer for this run. Authorization: bearer private-token"
    assert concise(message) == "Use --no-bearer for this run. Authorization: Bearer [redacted]"


def test_timezone_selection_and_rfc3339():
    record = logging.LogRecord("uvicorn.error", logging.INFO, "", 0, "started", (), None)
    record.created = 0.125
    config = AppConfig()

    def stamp():
        return json.loads(EventFormatter(config, as_json=True).format(record))["timestamp"]

    assert stamp() == datetime.fromtimestamp(0.125, timezone.utc).astimezone().isoformat(
        timespec="milliseconds"
    )
    config.display.datetime_timezone = "Asia/Shanghai"
    assert stamp() == "1970-01-01T08:00:00.125+08:00"
    config.logging.timezone = "UTC"
    assert stamp() == "1970-01-01T00:00:00.125+00:00"
    config.logging.timezone = "America/New_York"
    assert stamp().endswith("-05:00")
    record.created = datetime(2026, 7, 1, tzinfo=timezone.utc).timestamp()
    assert stamp().endswith("-04:00")
    config.logging.timezone = "Bad/Zone"
    with pytest.raises(click.ClickException, match="Unknown log timezone"):
        stamp()


def test_server_log_captures_access_and_app_and_closes(tmp_path, capsys):
    log = tmp_path / "nested" / "custom.jsonl"
    cfg = AppConfig(
        data_dir=str(tmp_path),
        logging=dict(server_path=str(log), timezone="Asia/Shanghai", json=False, level="DEBUG"),
    )
    with server_logging(cfg):
        logger.info("index.file_complete", file=str(tmp_path / "测试.pdf"), chunks=2)
        logger.info(
            "retrieval.search", query="private-search", filters={"a": "private-search"}, returned=1
        )
        logging.getLogger("uvicorn.access").info(
            '%s - "%s %s HTTP/%s" %d',
            "127.0.0.1:2345",
            "DELETE",
            "/mcp?session_id=private-id",
            "1.1",
            200,
        )
        logging.getLogger("uvicorn.error").warning("Bearer private-token")
    streams = capsys.readouterr()
    assert not streams.out
    assert "+08:00 DEBUG   DELETE /mcp 200 OK" in streams.err
    content = log.read_text(encoding="utf-8")
    assert "测试.pdf" in content
    assert "private-" not in content + streams.err
    rows = [json.loads(line) for line in content.splitlines()]
    assert all(row["timestamp"].endswith("+08:00") for row in rows)
    assert [row["event"] for row in rows] == [
        "server.start",
        "index.file_complete",
        "retrieval.search",
        "http.request",
        "Bearer [redacted]",
        "server.stop",
    ]
    assert rows[3]["method"] == "DELETE" and rows[3]["path"] == "/mcp" and rows[3]["status"] == 200
    assert rows[1]["file"] == "测试.pdf"
    logger.info("after.close")
    assert log.read_text(encoding="utf-8") == content
    log.unlink()


def test_rotation_and_console_level(tmp_path, capsys):
    cfg = AppConfig(
        data_dir=str(tmp_path), logging=dict(level="WARNING", max_bytes=560, backup_count=2)
    )
    log = tmp_path / "logs" / "server.jsonl"
    assert Path(cfg.logging.server_path) == log
    with server_logging(cfg):
        for i in range(25):
            logger.info("index.file_complete", file=f"{i}.pdf")
    assert not capsys.readouterr().err
    assert {p.name for p in log.parent.iterdir()} == {log.name, log.name + ".1", log.name + ".2"}
    assert "24.pdf" in log.read_text(encoding="utf-8")
    assert (
        load_config(Path(__file__).resolve().parents[1] / "config.example.yaml").logging
        == AppConfig().logging
    )


def test_serve_filters_http_and_summarizes_exceptions(tmp_path, capsys):
    import anyio

    cfg = AppConfig(data_dir=str(tmp_path))
    with server_logging(cfg):
        for status in (200, 202, 401, 403, 500):
            logging.getLogger("uvicorn.access").info(
                '%s - "%s %s HTTP/%s" %d', "127.0.0.1:1234", "POST", "/mcp?q=private", "1.1", status
            )
        try:
            raise anyio.ClosedResourceError()
        except anyio.ClosedResourceError:
            logging.getLogger("mcp.server.streamable_http").exception(
                "Error in standalone SSE writer"
            )
        try:
            raise RuntimeError("connection lost\nBearer private")
        except RuntimeError:
            logging.getLogger("uvicorn.error").exception("Exception in ASGI application")
        logger.warning(
            "reranker.failed",
            error='Traceback (most recent call last):\n  File "private"\nTimeoutError: timed out',
        )
        logger.info("mcp.tool_complete", tool="list_papers", duration_ms=9)
    console = capsys.readouterr().err
    raw = Path(cfg.logging.server_path).read_text(encoding="utf8")
    assert all(
        t not in raw + console
        for t in ("Traceback", "private", "ClosedResourceError", "POST /mcp 200")
    )
    assert (
        "list_papers completed in 9 ms" in console and "SSE stream closed during write" in console
    )
    assert "RuntimeError: connection lost" in console and "TimeoutError: timed out" in console
    rows = [json.loads(line) for line in raw.splitlines()]
    assert [(r["status"], r["level"]) for r in rows if r["event"] == "http.request"] == [
        (401, "warning"),
        (403, "warning"),
        (500, "error"),
    ]
    assert next(r for r in rows if r["event"] == "mcp.stream_closed")["level"] == "info"


def test_warning_level_keeps_denied_requests(tmp_path, capsys):
    cfg = AppConfig(data_dir=str(tmp_path), logging=dict(level="WARNING"))
    with server_logging(cfg):
        logging.getLogger("uvicorn.access").info(
            "%s %s %s %s %s", "127.0.0.1", "GET", "/mcp", "1.1", 401
        )
    output = capsys.readouterr().err
    assert "WARNING GET /mcp 401 Unauthorized" in output and "INFO" not in output


@pytest.mark.parametrize("level", ["INFO", "WARNING", "ERROR", "DEBUG"])
def test_asyncio_proactor_reset_only_visible_in_debug(tmp_path, capsys, level):
    import asyncio
    import io

    cfg = AppConfig(data_dir=str(tmp_path), logging={"level": level})
    target = logging.getLogger("asyncio")
    original = target.handlers, target.level, target.propagate
    root = logging.getLogger()
    output = io.StringIO()
    handler = logging.StreamHandler(output)
    root.addHandler(handler)

    async def simulate():
        try:
            exc = ConnectionResetError("[WinError 10054] Connection reset by peer")
            exc.winerror = 10054
            raise exc
        except ConnectionResetError as error:
            asyncio.get_running_loop().call_exception_handler(
                {
                    "message": "Exception in callback _ProactorBasePipeTransport._call_connection_lost()",
                    "exception": error,
                    "handle": "private-handle",
                }
            )
            logging.getLogger("asyncio").exception("Unrelated request failed")

    try:
        with server_logging(cfg):
            asyncio.run(simulate())
    finally:
        root.removeHandler(handler)
    assert original == (target.handlers, target.level, target.propagate)
    assert "10054" not in output.getvalue()
    console = capsys.readouterr().err
    assert "Unrelated request failed" in console
    assert ("_call_connection_lost" in console) == (level == "DEBUG")
    assert console.count("Traceback (most recent call last)") == int(level == "DEBUG")
    raw = Path(cfg.logging.server_path).read_text(encoding="utf8")
    assert "Traceback" not in raw and "private-handle" not in raw + console
    events = [json.loads(line) for line in raw.splitlines()]
    reset = [e for e in events if e["event"] == "asyncio.connection_reset"]
    assert len(reset) == 1 and reset[0]["level"] == "error" and reset[0]["winerror"] == 10054
    assert "ConnectionResetError" in reset[0]["exception"]
