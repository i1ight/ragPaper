from __future__ import annotations

from pathlib import Path

from rag_paper.metadata import metadata_for_pdf, metadata_key_for_pdf


def test_key_round_trip_uses_resolved_path(tmp_path: Path) -> None:
    pdf = tmp_path / "paper.pdf"
    pdf.write_text("x")
    meta: dict[str, dict] = {}

    key = metadata_key_for_pdf(meta, pdf)
    assert key == str(pdf.resolve())

    meta[key] = {"title": "T"}
    assert metadata_for_pdf(meta, pdf) == {"title": "T"}


def test_legacy_name_key_without_source_path_is_trusted(tmp_path: Path) -> None:
    pdf = tmp_path / "paper.pdf"
    pdf.write_text("x")
    meta = {"paper.pdf": {"title": "Legacy", "authors": ["A"]}}

    assert metadata_for_pdf(meta, pdf)["title"] == "Legacy"
    assert metadata_key_for_pdf(meta, pdf) == "paper.pdf"


def test_name_key_with_matching_source_path_is_reused(tmp_path: Path) -> None:
    pdf = tmp_path / "paper.pdf"
    pdf.write_text("x")
    resolved = str(pdf.resolve())
    meta = {"paper.pdf": {"source_path": resolved, "title": "T"}}

    assert metadata_for_pdf(meta, pdf)["title"] == "T"
    assert metadata_key_for_pdf(meta, pdf) == "paper.pdf"


def test_same_named_pdfs_in_different_dirs_do_not_collide(tmp_path: Path) -> None:
    a = tmp_path / "dirA" / "main.pdf"
    b = tmp_path / "dirB" / "main.pdf"
    a.parent.mkdir(parents=True)
    b.parent.mkdir(parents=True)
    a.write_text("a")
    b.write_text("b")

    # dirA's paper already enriched under a filename key, carrying its source_path.
    meta = {"main.pdf": {"source_path": str(a.resolve()), "doi": "10.1/a"}}

    # dirB's paper must NOT inherit dirA's metadata...
    assert metadata_for_pdf(meta, b) == {}
    # ...and must target its own resolved key instead of overwriting the name key.
    assert metadata_key_for_pdf(meta, b) == str(b.resolve())


def test_resolved_key_is_preferred_over_stale_name_key(tmp_path: Path) -> None:
    pdf = tmp_path / "paper.pdf"
    pdf.write_text("x")
    resolved = str(pdf.resolve())
    meta = {
        "paper.pdf": {"title": "Stale"},  # legacy filename key
        resolved: {"title": "Fresh", "source_path": resolved},
    }

    assert metadata_for_pdf(meta, pdf)["title"] == "Fresh"
