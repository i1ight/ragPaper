import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import click
import pytest

from rag_paper.config import AppConfig, load_config
from rag_paper.logging import EventFormatter, logger, server_logging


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
        logging=dict(server_path=str(log), timezone="Asia/Shanghai", json=False),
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
    assert "+08:00 INFO uvicorn.access http.request" in streams.err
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
