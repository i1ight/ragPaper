from __future__ import annotations

from pathlib import Path

from rag_paper.config import AppConfig
from rag_paper.indexer import (
    _index_status_paper_entry,
    load_index_status,
    record_index_status,
)


def _config(tmp_path: Path) -> AppConfig:
    config = AppConfig()
    config.indexing.status_path = str(tmp_path / "index_status.json")
    return config


def test_load_index_status_empty_when_no_file(tmp_path: Path) -> None:
    config = _config(tmp_path)
    assert load_index_status(config, limit=5) == []


def test_record_and_load_index_status_newest_first(tmp_path: Path) -> None:
    config = _config(tmp_path)

    record_index_status(
        config,
        command="index",
        duration_seconds=1.0,
        total_chunks=10,
        mode={"update_metadata_only": False},
        result={"indexed_files": 1, "chunks": 12},
    )
    record_index_status(
        config,
        command="index",
        duration_seconds=2.0,
        total_chunks=12,
        mode={"update_metadata_only": True},
        result={"papers": 1, "chunks_updated": 2},
    )

    latest = load_index_status(config, limit=1)
    assert len(latest) == 1
    assert latest[0]["result"] == {"papers": 1, "chunks_updated": 2}  # newest record
    assert latest[0]["command"] == "index"
    assert latest[0]["total_chunks"] == 12

    history = load_index_status(config, limit=10)
    assert [record["total_chunks"] for record in history] == [12, 10]  # newest first


def test_record_index_status_caps_history(tmp_path: Path) -> None:
    config = _config(tmp_path)
    for index in range(30):
        record_index_status(
            config,
            command="index",
            duration_seconds=0.1,
            total_chunks=index,
            mode={},
            result={"indexed_files": index},
            max_history=5,
        )

    history = load_index_status(config, limit=50)
    assert len(history) == 5
    # Newest first -> the five most recent indices (29 down to 25).
    assert [record["result"]["indexed_files"] for record in history] == [29, 28, 27, 26, 25]


def test_record_index_status_tolerates_corrupt_existing_file(tmp_path: Path) -> None:
    config = _config(tmp_path)
    path = config.index_status_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not valid json", encoding="utf-8")

    record_index_status(
        config,
        command="index",
        duration_seconds=1.0,
        total_chunks=5,
        mode={},
        result={"indexed_files": 1},
    )

    history = load_index_status(config, limit=5)
    assert len(history) == 1  # corrupt file replaced by the new record
    assert history[0]["result"] == {"indexed_files": 1}


def test_index_status_paper_entry_carries_lookup_keys(tmp_path: Path) -> None:
    pdf = tmp_path / "paper.pdf"
    pdf.write_text("x")
    metadata_map = {
        str(pdf.resolve()): {"title": "My Paper", "doi": "10.1/x", "year": 2024}
    }

    entry = _index_status_paper_entry(pdf, 19, metadata_map)

    assert entry["file_name"] == "paper.pdf"
    assert entry["title"] == "My Paper"
    assert entry["doi"] == "10.1/x"
    assert entry["year"] == 2024
    assert entry["chunks"] == 19


def test_index_status_record_carries_updated_papers(tmp_path: Path) -> None:
    config = _config(tmp_path)
    record_index_status(
        config,
        command="index",
        duration_seconds=5.0,
        total_chunks=5393,
        mode={"update_metadata_only": False},
        result={
            "indexed_files": 1,
            "skipped_files": 186,
            "chunks": 19,
            "updated_papers": [
                {
                    "file_name": "new.pdf",
                    "title": "A Newly Indexed Paper",
                    "doi": "10.1/new",
                    "year": 2026,
                    "chunks": 19,
                }
            ],
            "updated_papers_total": 1,
        },
    )

    latest = load_index_status(config, limit=1)[0]
    papers = latest["result"]["updated_papers"]
    assert len(papers) == 1
    # The AI-facing lookup keys survive the round-trip.
    assert papers[0]["doi"] == "10.1/new"
    assert papers[0]["title"] == "A Newly Indexed Paper"
    assert papers[0]["file_name"] == "new.pdf"
    assert latest["result"]["updated_papers_total"] == 1
