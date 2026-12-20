from __future__ import annotations

from rag_paper.title_quality import parse_filename_title_and_year, pick_title_line


def test_pick_title_line_returns_first_title_like_line() -> None:
    # A short, title-like line beats a longer affiliation below it — the old
    # longest-line heuristic would have picked the affiliation.
    lines = [
        "[Page 1]",
        "Deep Learning for Code Search",
        "Alice Smith, Bob Jones",
        "Department of Computer Science and Engineering, Example University, "
        "Very Long Affiliation String That Goes On And On Here",
    ]
    assert pick_title_line(lines) == "Deep Learning for Code Search"


def test_pick_title_line_skips_section_headers() -> None:
    # "Introduction" is long enough to pass the length band but is a section
    # heading, so it must be skipped in favour of the real title below it.
    lines = ["Introduction", "A Novel Approach to Quantum Error Correction"]
    assert pick_title_line(lines) == "A Novel Approach to Quantum Error Correction"


def test_pick_title_line_skips_abstract_header() -> None:
    lines = ["Abstract", "Self-Supervised Representation Learning for Proteins"]
    assert pick_title_line(lines) == "Self-Supervised Representation Learning for Proteins"


def test_pick_title_line_skips_numbered_section_header() -> None:
    lines = ["1. Introduction", "Graph Neural Networks: A Review of Methods"]
    assert pick_title_line(lines) == "Graph Neural Networks: A Review of Methods"


def test_pick_title_line_ignores_page_markers() -> None:
    lines = ["[Page 1]", "Real Title Here"]
    assert pick_title_line(lines) == "Real Title Here"


def test_pick_title_line_falls_back_to_file_name() -> None:
    lines = ["Abstract", "References", "1"]
    assert pick_title_line(lines, file_name="my_paper_2024.pdf") == "my paper 2024"


def test_pick_title_line_only_scans_the_top() -> None:
    # A title-like line buried well past the scan window must not be chosen; the
    # filename fallback kicks in instead.
    junk = ["Abstract"] + ["xxxx"] * 15
    junk.append("A Real Title That Appeared Far Too Late")
    assert pick_title_line(junk, file_name="report.pdf") == "report"


def test_pick_title_line_empty_input() -> None:
    assert pick_title_line([], file_name="x.pdf") == "x"
    assert pick_title_line([]) == ""


def test_parse_filename_extracts_zotero_title_and_year() -> None:
    title, year = parse_filename_title_and_year(
        "Devlin 等 - 2019 - BERT Pre-training of Deep Bidirectional Transformers.pdf"
    )
    assert title == "BERT Pre-training of Deep Bidirectional Transformers"
    assert year == 2019


def test_parse_filename_preserves_internal_dashes() -> None:
    title, year = parse_filename_title_and_year("Dong 和 X - 2024 - Some - Title - Part.pdf")
    assert title == "Some - Title - Part"
    assert year == 2024


def test_parse_filename_returns_empty_for_non_zotero_names() -> None:
    assert parse_filename_title_and_year("plain_name.pdf") == ("", None)
    assert parse_filename_title_and_year("no year - here.pdf") == ("", None)
    assert parse_filename_title_and_year("Author - Title.pdf") == ("", None)


def test_arxiv_margin_stamp_is_not_a_title() -> None:
    lines = ["arXiv:1706.03762v7  [cs.CL]  2 Aug 2023", "Attention Is All You Need"]
    assert pick_title_line(lines) == "Attention Is All You Need"
