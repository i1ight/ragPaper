from __future__ import annotations

from pathlib import Path

from rag_paper.config import AppConfig
from rag_paper.models import SearchResult
from rag_paper.reranker import format_prompt, parse_yes_no, score_from_logprobs
from rag_paper.retrieval import HybridRetriever


def test_parse_yes_no_recognizes_answers() -> None:
    assert parse_yes_no("yes") == 1.0
    assert parse_yes_no("yes.") == 1.0
    assert parse_yes_no("Yes, the document is relevant.") == 1.0
    assert parse_yes_no("No.") == 0.0
    assert parse_yes_no("no") == 0.0
    assert parse_yes_no("") == 0.0
    assert parse_yes_no(None) == 0.0
    assert parse_yes_no("maybe") == 0.0  # unparseable -> not relevant


def test_score_from_logprobs_continuous_p_yes() -> None:
    relevant = {
        "token": "yes",
        "top_logprobs": [
            {"token": "yes", "logprob": -0.24},
            {"token": "Yes", "logprob": -3.94},
            {"token": "1", "logprob": -4.61},
            {"token": "no", "logprob": -5.50},
        ],
    }
    assert score_from_logprobs(relevant) > 0.95  # ~0.995

    irrelevant = {
        "token": "No",
        "top_logprobs": [
            {"token": "No", "logprob": -0.74},
            {"token": "no", "logprob": -1.53},
            {"token": "0", "logprob": -4.69},
        ],
    }
    assert score_from_logprobs(irrelevant) == 0.0  # no yes-family mass


def test_score_from_logprobs_returns_none_without_yes_no() -> None:
    assert score_from_logprobs({}) is None
    assert score_from_logprobs({"top_logprobs": [{"token": "maybe", "logprob": -0.1}]}) is None
    assert score_from_logprobs(None) is None


def test_format_prompt_builds_raw_qwen3_reranker_prompt() -> None:
    prompt = format_prompt("instr", "query", "x" * 10_000)
    assert "<Instruct>: instr" in prompt
    assert "<Query>: query" in prompt
    assert "<|im_start|>assistant" in prompt
    assert "<think>\n\n</think>" in prompt  # bypass reasoning -> first token is yes/no
    assert len(prompt) < 10_000  # document was truncated


class _FakeReranker:
    def __init__(self, scores: dict[str, float]) -> None:
        self._scores = scores

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        return [self._scores.get(document, 0.0) for _, document in pairs]


class _BoomReranker:
    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        raise RuntimeError("boom")


def _retriever(tmp_path: Path) -> HybridRetriever:
    config = AppConfig()
    config.chroma.persist_dir = str(tmp_path / "chroma")
    return HybridRetriever(config)


def test_rerank_promotes_relevant_over_higher_fused(tmp_path: Path) -> None:
    retriever = _retriever(tmp_path)
    retriever._reranker = _FakeReranker({"relevant passage": 1.0, "off-topic text": 0.0})

    ranked = [
        SearchResult("irr", "off-topic text", {}, score=0.9),  # high fused, irrelevant
        SearchResult("rel", "relevant passage", {}, score=0.5),  # lower fused, relevant
    ]
    out = retriever._rerank("q", ranked)

    assert [r.chunk_id for r in out] == ["rel", "irr"]
    assert out[0].rerank_score == 1.0
    assert out[1].rerank_score == 0.0


def test_rerank_preserves_fused_order_within_same_relevance(tmp_path: Path) -> None:
    retriever = _retriever(tmp_path)
    retriever._reranker = _FakeReranker({"a": 1.0, "b": 1.0})  # both relevant

    ranked = [
        SearchResult("c1", "a", {}, score=0.8),
        SearchResult("c2", "b", {}, score=0.6),
    ]
    out = retriever._rerank("q", ranked)
    assert [r.chunk_id for r in out] == ["c1", "c2"]  # fused order preserved within group


def test_rerank_degrades_to_fused_when_provider_fails(tmp_path: Path) -> None:
    retriever = _retriever(tmp_path)
    retriever._reranker = _BoomReranker()

    ranked = [
        SearchResult("c1", "a", {}, score=0.8),
        SearchResult("c2", "b", {}, score=0.6),
    ]
    out = retriever._rerank("q", ranked)
    assert out == ranked  # unchanged, no exception propagated
