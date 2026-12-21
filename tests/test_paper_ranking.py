from types import SimpleNamespace

import pymupdf
import pytest

from rag_paper.arxiv import arxiv_metadata
from rag_paper.catalog import fields
from rag_paper.config import AppConfig
from rag_paper.models import SearchResult
from rag_paper.pdf import extract_pdf_text
from rag_paper.ranking import PaperRanking
from rag_paper.retrieval import BM25Corpus, HybridRetriever, result_to_dict
from rag_paper.title_quality import join_title_lines, pick_title_line


def test_first_page_identifiers_and_hyphenation(tmp_path):
    pdf = tmp_path / "sample.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((40, 40), "Published as a conference paper at ICLR 2026")
        page.insert_text((40, 90), "NARRATIVE UNDER-\nSTANDING", fontsize=17)
        page.insert_text((40, 700), "arXiv:2401.01234v3  [cs.AI]  14 Jan 2025")
        doc.save(pdf)
    metadata = fields(extract_pdf_text(pdf).metadata)
    assert metadata == dict(
        title="NARRATIVE UNDERSTANDING",
        year=2026,
        preprint_year=2024,
        arxiv_id="2401.01234",
        arxiv_version="v3",
        arxiv_category="cs.AI",
    )
    manual = extract_pdf_text(pdf, {"year": 2027, "title": "Curated Title"}).metadata
    assert manual["title"] == "Curated Title" and manual["year"] == 2027
    assert "doi" not in manual


def test_title_continuation_and_compounds():
    assert (
        pick_title_line(["A Study of Repre-", "sentations", "Abstract"])
        == "A Study of Representations"
    )
    assert join_title_lines(["Multi-", "Agent Learning"]) == "Multi-Agent Learning"
    assert join_title_lines(["SELF-", "SUPERVISED LEARN-", "ING"]) == "SELF-SUPERVISED LEARNING"


def test_preprint_sources():
    assert arxiv_metadata("1706.03762v7", "") == dict(
        arxiv_id="1706.03762", arxiv_version="v7", preprint_year=2017
    )
    assert arxiv_metadata("paper", "arXiv:hep-th/9901001v1")["preprint_year"] == 1999
    assert not arxiv_metadata("paper", "We extend arXiv:1706.03762 [cs.CL].")
    assert not arxiv_metadata("paper", "arXiv:2413.01234")
    assert arxiv_metadata("paper", "arXiv:1706.03762v7 [cs.CL]", "1810.04805") == dict(
        arxiv_id="1810.04805", preprint_year=2018
    )


def test_section_weights_follow_chunk_order_and_reset():
    metadata = [dict(paper_id="paper", chunk_index=i) for i in (3, 1, 2, 0, 4)]
    metadata[4]["chunk_type"] = "abstract"
    rank = PaperRanking(
        ["appendix", "refs", "next", "first", "abstract"],
        ["Appendix A\nDetails", "7. References\n[1] Paper", "More citations", "Title", "Summary"],
        metadata,
    )
    assert rank.weights["refs"] == rank.weights["next"] < 1
    assert rank.weights["first"] == rank.weights["abstract"] > 1
    assert "appendix" not in rank.weights


@pytest.mark.parametrize(
    ("query", "kind"),
    [
        ("MULTI-AGENT: learning", "title"),
        ("doi:10.1234/ABC", "doi"),
        ("https://doi.org/10.1234/abc", "doi"),
        ("arXiv:2401.01234", "arxiv"),
        ("https://arxiv.org/pdf/2401.01234v2.pdf", "arxiv"),
    ],
)
def test_exact_match_outside_candidates_and_filters(query, kind, tmp_path):
    metadata = dict(
        paper_id="target",
        title="Multi Agent Learning",
        doi="10.1234/ABC",
        year=2025,
        arxiv_id="2401.01234",
        arxiv_version="v2",
        chunk_index=0,
    )
    corpus = BM25Corpus(
        ["citation", "body", "first"],
        ["Other text", "Methods", "Title"],
        [dict(year=2024), dict(metadata, chunk_index=1), metadata],
    )
    corpus.score = lambda *a, **kw: {}
    retriever = object.__new__(HybridRetriever)
    retriever.config = AppConfig(data_dir=str(tmp_path))
    retriever._refresh_if_stale = lambda: None
    retriever._get_bm25_corpus = lambda: corpus
    retriever._vector_search = lambda *a, **kw: {}
    retriever.stats = SimpleNamespace(write=lambda record: None)
    retriever._reranker = None
    hits = retriever.search(query, top_k=1, group_by_paper=True)
    assert hits[0].chunk_id == "first" and result_to_dict(hits[0])["exact_match"] == kind
    assert not retriever.search(query, year=2024)
    assert not retriever.search("2401.01234v1")


def test_tiny_rerank_margin_does_not_override_fusion():
    retriever = object.__new__(HybridRetriever)
    retriever.config = AppConfig()
    retriever._reranker = SimpleNamespace(score_pairs=lambda pairs: [0.997754, 0.998204])
    hits = [
        SearchResult("target", "Title", {}, 0.03279),
        SearchResult("ref", "Citation", {}, 0.01563),
    ]
    assert retriever._rerank("topic", hits)[0].chunk_id == "target"
    retriever._reranker.score_pairs = lambda pairs: [1.0]
    assert retriever._rerank("topic", hits) == hits


def test_exact_results_keep_model_scores_and_survive_small_window():
    retriever = object.__new__(HybridRetriever)
    retriever.config = AppConfig(reranker={"top_k": 2})
    retriever._reranker = SimpleNamespace(score_pairs=lambda pairs: [0.0, 1.0])
    hits = [
        SearchResult("first", "Title", {}, 0, exact_match="title"),
        SearchResult("other", "Other", {}, 1.0),
    ]
    ranked = retriever._rerank("title", hits)
    assert ranked[0].exact_match == "title" and ranked[0].rerank_score == 0
    assert ranked[1].rerank_score == 1
