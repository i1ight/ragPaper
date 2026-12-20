from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from rag_paper.config import AppConfig, MetadataEnrichmentConfig
from rag_paper.enrichment import (
    EnrichmentTarget,
    MetadataWork,
    _accept_work,
    _build_abstract_chunk,
    _evaluate_work,
    _first_doi,
    _lookup_work,
    _merge_work_metadata,
    _title_similarity,
    _work_from_crossref_message,
    _work_from_openalex_message,
    enrich_targets,
    extract_doi,
    infer_title,
)


def test_extract_doi_trims_trailing_punctuation() -> None:
    assert extract_doi("DOI: 10.1145/3368089.3409702.") == "10.1145/3368089.3409702"


def test_infer_title_uses_metadata_before_text() -> None:
    assert infer_title({"title": "Metadata Title"}, "A Much Longer Text Title") == "Metadata Title"


def test_infer_title_prefers_topmost_title_line_over_longer_affiliation() -> None:
    text = (
        "\n\n[Page 1]\nDeep Learning for Code Search\n\n"
        "Alice Smith, Bob Jones\n"
        "Department of Computer Science and Engineering, Example University\n\n"
        "Abstract\nThis paper studies code search."
    )
    # The affiliation line is longer than the title, but the title sits at the
    # top, so it must win.
    assert infer_title({}, text) == "Deep Learning for Code Search"


def test_parse_and_merge_crossref_work() -> None:
    work = _work_from_crossref_message(
        {
            "DOI": "10.1000/test",
            "title": ["Example Paper"],
            "author": [{"given": "Ada", "family": "Lovelace"}],
            "issued": {"date-parts": [[2024, 1, 1]]},
            "container-title": ["ExampleConf"],
            "publisher": "Example Publisher",
            "URL": "https://doi.org/10.1000/test",
            "score": 10.5,
        }
    )

    assert work is not None
    metadata = _merge_work_metadata({"tags": ["rag"]}, work, force=False)

    assert metadata["doi"] == "10.1000/test"
    assert metadata["title"] == "Example Paper"
    assert metadata["authors"] == ["Ada Lovelace"]
    assert metadata["year"] == 2024
    assert metadata["tags"] == ["rag"]


def test_parse_openalex_work() -> None:
    work = _work_from_openalex_message(
        {
            "id": "https://openalex.org/W123",
            "doi": "https://doi.org/10.1000/openalex",
            "display_name": "OpenAlex Paper",
            "authorships": [{"author": {"display_name": "Grace Hopper"}}],
            "publication_year": 2025,
            "primary_location": {"source": {"display_name": "Journal"}},
            "abstract_inverted_index": {"hello": [0], "world": [1]},
            "referenced_works": ["https://openalex.org/W456"],
            "cited_by_count": 7,
        }
    )

    assert work is not None
    assert work.source == "openalex"
    assert work.doi == "10.1000/openalex"
    assert work.authors == ["Grace Hopper"]
    assert work.abstract == "hello world"
    assert work.referenced_work_ids == ["https://openalex.org/W456"]
    assert work.cited_by_count == 7


def _work(
    title: str = "Original Paper Title",
    doi: str = "10.1000/match",
    source: str = "crossref",
    score: float | None = 10.0,
    year: int = 2024,
) -> MetadataWork:
    return MetadataWork(
        source=source,
        doi=doi,
        title=title,
        authors=["Ada Lovelace"],
        year=year,
        container_title="ExampleConf",
        publisher="Example Publisher",
        url=f"https://doi.org/{doi}",
        score=score,
    )


def _target(text: str = "", metadata: dict[str, Any] | None = None) -> EnrichmentTarget:
    return EnrichmentTarget(path=Path("paper.pdf"), metadata=metadata or {}, text=text)


class _FakeClient:
    def __init__(
        self,
        config: MetadataEnrichmentConfig,
        doi_work: MetadataWork | None = None,
        title_work: MetadataWork | None = None,
    ) -> None:
        self.config = config
        self._doi_work = doi_work
        self._title_work = title_work
        self.doi_calls: list[str] = []
        self.title_calls: list[str] = []

    def lookup_by_doi(self, doi: str) -> MetadataWork | None:
        self.doi_calls.append(doi)
        return self._doi_work

    def query_by_title(self, title: str) -> MetadataWork | None:
        self.title_calls.append(title)
        return self._title_work

    def close(self) -> None:  # mirrors the real client interface for enrich_targets
        pass


class _FakeCache:
    def __init__(self, hits: dict[tuple[str, str, str], dict[str, Any]] | None = None) -> None:
        self.hits = hits or {}
        self.set_calls: list[tuple[str, str, str, dict[str, Any]]] = []

    def get(self, provider: str, query_type: str, query_value: str) -> dict[str, Any] | None:
        return self.hits.get((provider, query_type, query_value))

    def set(
        self, provider: str, query_type: str, query_value: str, payload: dict[str, Any]
    ) -> None:
        self.set_calls.append((provider, query_type, query_value, payload))


class _FakeStore:
    def __init__(self) -> None:
        self.upserted: list = []

    def upsert_chunks(self, chunks: list) -> None:
        self.upserted.extend(chunks)


def test_title_similarity_identical_and_disjoint() -> None:
    assert _title_similarity("Attention Is All You Need", "attention is all you need") == 1.0
    # Disjoint titles must land well below the default 0.6 acceptance threshold.
    assert _title_similarity("Cooking for Beginners", "Quantum Field Theory") < 0.4


def test_first_doi_prefers_trusted_over_speculative() -> None:
    trusted, speculative = _first_doi({"doi": "10.1000/user"}, "cites 10.9999/other")
    assert trusted == "10.1000/user"
    assert speculative is None


def test_first_doi_treats_url_as_trusted() -> None:
    trusted, speculative = _first_doi(
        {"url": "https://doi.org/10.2000/from-url"}, "body cites 10.9999/body"
    )
    assert trusted == "10.2000/from-url"
    assert speculative is None


def test_first_doi_falls_back_to_speculative_from_text() -> None:
    trusted, speculative = _first_doi({}, "see 10.3000/text-only for more")
    assert trusted is None
    assert speculative == "10.3000/text-only"


def test_lookup_work_rejects_speculative_doi_with_mismatched_title() -> None:
    config = MetadataEnrichmentConfig()
    text = "Original Paper Title\n\nIntro that cites 10.9999/wrong-paper on related work."
    client = _FakeClient(config, doi_work=_work(title="A Completely Different Topic", doi="10.9999/wrong-paper"))
    target = _target(text=text, metadata={})

    result = _lookup_work(client, "crossref", _FakeCache(), target, target.metadata, force=False)

    assert result is None
    assert client.doi_calls == ["10.9999/wrong-paper"]


def test_lookup_work_accepts_speculative_doi_with_matching_title() -> None:
    config = MetadataEnrichmentConfig()
    text = "Original Paper Title\n\npreprint with doi 10.1000/match"
    client = _FakeClient(config, doi_work=_work(title="Original Paper Title", doi="10.1000/match"))
    target = _target(text=text, metadata={})

    result = _lookup_work(client, "crossref", _FakeCache(), target, target.metadata, force=False)

    assert result is not None
    assert result.doi == "10.1000/match"
    assert client.title_calls == []


def test_lookup_work_accepts_user_supplied_doi_even_on_mismatch() -> None:
    # In normal mode (no force/reverify) a user-supplied DOI is trusted and kept
    # without a title check. (force/reverify would instead re-check it.)
    config = MetadataEnrichmentConfig()
    client = _FakeClient(config, doi_work=_work(title="Totally Different", doi="10.1000/user"))
    target = _target(text="", metadata={"doi": "10.1000/user", "title": "User Paper"})

    result = _lookup_work(client, "crossref", _FakeCache(), target, target.metadata, force=False)

    assert result is not None
    assert client.title_calls == []


def test_lookup_work_rejects_low_similarity_title_match() -> None:
    config = MetadataEnrichmentConfig()
    client = _FakeClient(
        config, title_work=_work(title="Quantum Computing Survey", doi="10.1000/qc")
    )
    target = _target(text="Cooking Recipes for Beginners\n\nBody text about cooking.", metadata={})

    result = _lookup_work(client, "crossref", _FakeCache(), target, target.metadata, force=True)

    assert result is None
    assert client.title_calls == ["Cooking Recipes for Beginners"]


def test_lookup_work_verifies_cached_doi_against_current_target() -> None:
    # A cached result for a DOI that merely appears as a citation in this PDF must
    # still be checked against THIS paper's title, not trusted blindly.
    config = MetadataEnrichmentConfig()
    cached_payload = asdict(_work(title="Some Other Paper", doi="10.1000/cached"))
    cache = _FakeCache(hits={("crossref", "doi", "10.1000/cached"): cached_payload})
    client = _FakeClient(config, doi_work=None, title_work=None)
    target = _target(text="see 10.1000/cached for background", metadata={"title": "My Real Title"})

    result = _lookup_work(client, "crossref", cache, target, target.metadata, force=False)

    assert result is None
    assert client.doi_calls == []  # cache hit short-circuited the provider call


def test_lookup_work_reverify_rechecks_stored_doi() -> None:
    # Stored DOI belongs to a different paper; title search (from the PDF text)
    # finds the right one. reverify derives the reference title from the text, so
    # the title must be in the text, not just the stored metadata.
    config = MetadataEnrichmentConfig()
    bad = _work(title="A Completely Different Topic", doi="10.9999/bad")
    good = _work(title="Original Paper Title", doi="10.1000/good")
    client = _FakeClient(config, doi_work=bad, title_work=good)
    target = _target(text="Original Paper Title\n\nBody text.", metadata={"doi": "10.9999/bad"})

    result = _lookup_work(
        client, "crossref", _FakeCache(), target, target.metadata, force=False, reverify=True
    )

    assert result is not None
    assert result.doi == "10.1000/good"  # corrected via title search
    assert client.doi_calls == ["10.9999/bad"]
    assert client.title_calls == ["Original Paper Title"]


def test_lookup_work_without_reverify_trusts_stored_doi() -> None:
    # Same setup as above, but normal mode trusts the stored DOI as-is.
    config = MetadataEnrichmentConfig()
    bad = _work(title="A Completely Different Topic", doi="10.9999/bad")
    good = _work(title="Original Paper Title", doi="10.1000/good")
    client = _FakeClient(config, doi_work=bad, title_work=good)
    target = _target(text="", metadata={"doi": "10.9999/bad", "title": "Original Paper Title"})

    result = _lookup_work(client, "crossref", _FakeCache(), target, target.metadata, force=False)

    assert result is not None
    assert result.doi == "10.9999/bad"  # trusted, not re-checked
    assert client.title_calls == []


def test_lookup_work_normal_mode_rejects_namesake_on_filename_year() -> None:
    # New behavior: even in normal mode (no force/reverify) the filename year gates
    # a title match, so a 2024 near-namesake is rejected for a 2019 paper.
    config = MetadataEnrichmentConfig()
    file_name = "Devlin - 2019 - BERT Pre-training.pdf"
    namesake = _work(title="BERT Pre-training", doi="10.1/namesake", year=2024)
    client = _FakeClient(config, title_work=namesake)
    target = _target(
        text="BERT Pre-training\n\nWe introduce BERT.", metadata={"file_name": file_name}
    )

    result = _lookup_work(client, "crossref", _FakeCache(), target, target.metadata, force=False)

    assert result is None  # rejected on year (2024 vs filename 2019)


def test_evaluate_work_high_for_strong_title_match() -> None:
    work = _work(title="Original Paper Title", doi="10.1/x")
    verdict = _evaluate_work(
        work,
        "Original Paper Title",
        is_trusted=False,
        min_similarity=0.6,
        min_similarity_high=0.85,
    )
    assert verdict.accepted
    assert verdict.confidence == "high"


def test_evaluate_work_low_for_weak_title_match() -> None:
    reference = "Alpha Beta Gamma Delta"
    work = _work(title="Alpha Beta Gamma Delta Epsilon Zeta", doi="10.1/x")
    # Pin the assumption: clears the 0.6 gate but is below the 0.85 strong bar.
    similarity = _title_similarity(reference, work.title)
    assert 0.6 <= similarity < 0.85

    verdict = _evaluate_work(
        work,
        reference,
        is_trusted=False,
        min_similarity=0.6,
        min_similarity_high=0.85,
    )
    assert verdict.accepted
    assert verdict.confidence == "low"


def test_evaluate_work_low_when_authors_disagree() -> None:
    # Strong title, but no surname overlap with the reference authors -> low.
    work = _work(title="Original Paper Title", doi="10.1/x")  # authors ["Ada Lovelace"]
    verdict = _evaluate_work(
        work,
        "Original Paper Title",
        is_trusted=False,
        min_similarity=0.6,
        min_similarity_high=0.85,
        reference_authors=["Alan Turing"],
    )
    assert verdict.accepted
    assert verdict.confidence == "low"


def test_evaluate_work_high_when_authors_agree() -> None:
    work = _work(title="Original Paper Title", doi="10.1/x")  # authors ["Ada Lovelace"]
    verdict = _evaluate_work(
        work,
        "Original Paper Title",
        is_trusted=False,
        min_similarity=0.6,
        min_similarity_high=0.85,
        reference_authors=["Ada Lovelace"],  # surname overlap
    )
    assert verdict.confidence == "high"


def test_evaluate_work_rejects_on_year_and_trusts_doi() -> None:
    reject = _evaluate_work(
        _work(title="Same Title", doi="10.1/x"),  # year 2024
        "Same Title",
        is_trusted=False,
        min_similarity=0.6,
        min_similarity_high=0.85,
        expected_year=2019,
    )
    assert not reject.accepted

    trusted = _evaluate_work(
        _work(title="Totally Different", doi="10.1/x"),
        "Some Other Title",
        is_trusted=True,
        min_similarity=0.6,
        min_similarity_high=0.85,
    )
    assert trusted.accepted and trusted.confidence == "high"


def test_enrich_targets_queues_low_confidence_match(tmp_path: Path, monkeypatch) -> None:
    from rag_paper import enrichment as enrichment_module

    pdf = tmp_path / "paper.pdf"
    pdf.write_text("x")
    resolved = str(pdf.resolve())

    config = AppConfig()
    config.indexing.metadata_path = str(tmp_path / "paper_metadata.json")
    config.metadata_enrichment.cache_path = str(tmp_path / "cache.sqlite3")
    config.metadata_enrichment.review_path = str(tmp_path / "review.jsonl")

    metadata_map = {resolved: {"title": "Original Paper Title", "source_path": resolved}}

    # Weak title: clears the 0.6 gate, below the 0.85 strong bar -> low confidence.
    work = MetadataWork(
        source="crossref",
        doi="10.1000/weak",
        title="Original Paper Title Epsilon Zeta",
        authors=["Ada Lovelace"],
        year=2024,
        container_title="C",
        publisher="P",
        url="https://doi.org/10.1000/weak",
        score=10.0,
    )
    fake_client = _FakeClient(MetadataEnrichmentConfig(), title_work=work)
    monkeypatch.setattr(
        enrichment_module, "_build_provider_clients", lambda cfg: {"crossref": fake_client}
    )

    target = EnrichmentTarget(
        path=pdf, metadata={"file_name": "paper.pdf"}, text="Original Paper Title\n\nBody."
    )
    summary = enrich_targets(config, [target], metadata_map=metadata_map, store=None)

    assert summary.updated_files == 0
    assert summary.low_confidence_files == 1
    assert "doi" not in metadata_map[resolved]  # not written
    assert summary.review_path == str(Path(config.metadata_enrichment.review_path).resolve())
    review_lines = Path(config.metadata_enrichment.review_path).read_text(encoding="utf-8").splitlines()
    assert len(review_lines) == 1
    assert "10.1000/weak" in review_lines[0]


def test_enrich_targets_dry_run_writes_nothing(tmp_path: Path, monkeypatch) -> None:
    from rag_paper import enrichment as enrichment_module

    pdf = tmp_path / "paper.pdf"
    pdf.write_text("x")
    resolved = str(pdf.resolve())

    config = AppConfig()
    config.indexing.metadata_path = str(tmp_path / "paper_metadata.json")
    config.metadata_enrichment.cache_path = str(tmp_path / "cache.sqlite3")

    metadata_map = {resolved: {"title": "Original Paper Title", "source_path": resolved}}

    work = MetadataWork(
        source="openalex",
        doi="10.1000/x",
        title="Original Paper Title",
        authors=["Ada"],
        year=2024,
        container_title="C",
        publisher="P",
        url="https://doi.org/10.1000/x",
        score=10.0,
        abstract="An abstract.",
    )
    fake_client = _FakeClient(MetadataEnrichmentConfig(), title_work=work)
    monkeypatch.setattr(
        enrichment_module, "_build_provider_clients", lambda cfg: {"openalex": fake_client}
    )

    target = EnrichmentTarget(path=pdf, metadata={"file_name": "paper.pdf"}, text="")
    summary = enrich_targets(
        config, [target], metadata_map=metadata_map, store=None, dry_run=True
    )

    assert summary.updated_files == 1  # would have written
    assert "doi" not in metadata_map[resolved]  # but nothing persisted
    assert "abstract" not in metadata_map[resolved]


def test_accept_work_rejects_near_namesake_on_year() -> None:
    # _work defaults to year=2024; the real paper is from 2019 per the filename.
    work = _work(title="Some Real Title", doi="10.1/x")  # year 2024
    assert not _accept_work(
        work, "Some Real Title", is_trusted=False, min_similarity=0.6, expected_year=2019
    )
    assert _accept_work(
        work, "Some Real Title", is_trusted=False, min_similarity=0.6, expected_year=2024
    )
    # No filename year available -> no year gate.
    assert _accept_work(
        work, "Some Real Title", is_trusted=False, min_similarity=0.6, expected_year=None
    )


def test_lookup_work_force_rejects_namesake_via_filename_year() -> None:
    # Filename carries the real title + year (2019); text is misleading boilerplate
    # that text-inference alone would pick. The stored DOI is a 2024 near-namesake.
    config = MetadataEnrichmentConfig()
    file_name = "Devlin 等 - 2019 - BERT Pre-training of Deep Bidirectional Transformers.pdf"
    namesake = _work(
        title="BERT Pre-training of Deep Bidirectional Transformers for X", doi="10.1/namesake"
    )  # year 2024
    real = _work(
        title="BERT Pre-training of Deep Bidirectional Transformers", doi="10.1/real", year=2019
    )
    client = _FakeClient(config, doi_work=namesake, title_work=real)
    target = _target(
        text="Published as a conference paper at NAACL 2019\n\nWe introduce BERT.",
        metadata={"doi": "10.1/namesake", "file_name": file_name},
    )

    result = _lookup_work(client, "crossref", _FakeCache(), target, target.metadata, force=True)

    # Namesake (2024) rejected on year; title search by the filename title finds real (2019).
    assert result is not None
    assert result.doi == "10.1/real"
    assert client.title_calls == ["BERT Pre-training of Deep Bidirectional Transformers"]


def test_enrich_targets_reverify_corrects_bad_doi(
    tmp_path: Path, monkeypatch
) -> None:
    from rag_paper import enrichment as enrichment_module

    pdf = tmp_path / "paper.pdf"
    pdf.write_text("x")
    resolved = str(pdf.resolve())

    config = AppConfig()
    config.indexing.metadata_path = str(tmp_path / "paper_metadata.json")
    config.metadata_enrichment.cache_path = str(tmp_path / "cache.sqlite3")

    metadata_map = {
        resolved: {
            "doi": "10.9999/bad",
            "title": "Original Paper Title",
            "source_path": resolved,
            "file_name": "paper.pdf",
        }
    }

    bad = _work(title="A Completely Different Topic", doi="10.9999/bad")
    good = _work(title="Original Paper Title", doi="10.1000/good")
    fake_client = _FakeClient(MetadataEnrichmentConfig(), doi_work=bad, title_work=good)
    monkeypatch.setattr(
        enrichment_module, "_build_provider_clients", lambda cfg: {"crossref": fake_client}
    )

    target = EnrichmentTarget(
        path=pdf, metadata={"file_name": "paper.pdf"}, text="Original Paper Title\n\nBody text."
    )
    summary = enrich_targets(config, [target], metadata_map=metadata_map, reverify=True)

    assert summary.updated_files == 1
    assert summary.skipped_files == 0  # reverify did not skip the file that already had a DOI
    assert metadata_map[resolved]["doi"] == "10.1000/good"


def test_build_abstract_chunk_requires_abstract() -> None:
    assert _build_abstract_chunk({}, Path("paper.pdf")) is None
    assert _build_abstract_chunk({"abstract": "   "}, Path("paper.pdf")) is None


def test_build_abstract_chunk_carries_title_and_stable_id() -> None:
    pdf = Path("paper.pdf")
    chunk = _build_abstract_chunk(
        {"abstract": "We study attention mechanisms.", "title": "Attention", "file_name": "paper.pdf"},
        pdf,
    )
    assert chunk is not None
    assert "Attention" in chunk.text
    assert "attention mechanisms" in chunk.text
    assert chunk.metadata["chunk_type"] == "abstract"
    assert chunk.metadata["source_path"] == str(pdf.resolve())

    # Content-independent id: same paper -> same id even if the abstract changes.
    other = _build_abstract_chunk({"abstract": "Different abstract."}, pdf)
    assert other is not None
    assert other.id == chunk.id


def test_enrich_targets_indexes_abstract_chunk_when_store_provided(
    tmp_path: Path, monkeypatch
) -> None:
    from rag_paper import enrichment as enrichment_module

    pdf = tmp_path / "paper.pdf"
    pdf.write_text("x")
    resolved = str(pdf.resolve())

    config = AppConfig()
    config.indexing.metadata_path = str(tmp_path / "paper_metadata.json")
    config.metadata_enrichment.cache_path = str(tmp_path / "cache.sqlite3")

    metadata_map = {
        resolved: {
            "title": "Original Paper Title",
            "source_path": resolved,
            "file_name": "paper.pdf",
        }
    }

    work = MetadataWork(
        source="openalex",
        doi="10.1000/x",
        title="Original Paper Title",
        authors=["Ada Lovelace"],
        year=2024,
        container_title="Conf",
        publisher="Pub",
        url="https://doi.org/10.1000/x",
        score=10.0,
        abstract="This paper studies attention mechanisms in depth.",
    )
    fake_client = _FakeClient(MetadataEnrichmentConfig(), title_work=work)
    monkeypatch.setattr(
        enrichment_module, "_build_provider_clients", lambda cfg: {"openalex": fake_client}
    )
    fake_store = _FakeStore()

    target = EnrichmentTarget(path=pdf, metadata={"file_name": "paper.pdf"}, text="")
    summary = enrich_targets(
        config, [target], metadata_map=metadata_map, store=fake_store
    )

    assert summary.updated_files == 1
    assert len(fake_store.upserted) == 1
    chunk = fake_store.upserted[0]
    assert chunk.metadata["chunk_type"] == "abstract"
    assert "attention mechanisms" in chunk.text
    assert chunk.metadata["source_path"] == resolved


def test_enrich_targets_without_store_still_enriches(tmp_path: Path, monkeypatch) -> None:
    # No store: abstract is saved to metadata but no chunk is upserted (no error).
    from rag_paper import enrichment as enrichment_module

    pdf = tmp_path / "paper.pdf"
    pdf.write_text("x")
    resolved = str(pdf.resolve())

    config = AppConfig()
    config.indexing.metadata_path = str(tmp_path / "paper_metadata.json")
    config.metadata_enrichment.cache_path = str(tmp_path / "cache.sqlite3")

    metadata_map = {resolved: {"title": "Original Paper Title", "source_path": resolved}}

    work = MetadataWork(
        source="openalex", doi="10.1000/x", title="Original Paper Title",
        authors=["Ada"], year=2024, container_title="C", publisher="P",
        url="https://doi.org/10.1000/x", score=10.0, abstract="An abstract.",
    )
    fake_client = _FakeClient(MetadataEnrichmentConfig(), title_work=work)
    monkeypatch.setattr(
        enrichment_module, "_build_provider_clients", lambda cfg: {"openalex": fake_client}
    )

    target = EnrichmentTarget(path=pdf, metadata={}, text="")
    summary = enrich_targets(config, [target], metadata_map=metadata_map, store=None)

    assert summary.updated_files == 1
    assert metadata_map[resolved]["abstract"] == "An abstract."


def test_accept_work_year_tolerance_is_two_years() -> None:
    work = _work(title="Same Title", doi="10.1/x")  # year 2024
    assert _accept_work(
        work, "Same Title", is_trusted=False, min_similarity=0.6, expected_year=2022
    )  # gap 2 -> ok
    assert not _accept_work(
        work, "Same Title", is_trusted=False, min_similarity=0.6, expected_year=2021
    )  # gap 3 -> rejected


def test_enrich_targets_reverify_clears_unmatched_keeps_user_fields(
    tmp_path: Path, monkeypatch
) -> None:
    from rag_paper import enrichment as enrichment_module

    pdf = tmp_path / "paper.pdf"
    pdf.write_text("x")
    resolved = str(pdf.resolve())

    config = AppConfig()
    config.indexing.metadata_path = str(tmp_path / "paper_metadata.json")
    config.metadata_enrichment.cache_path = str(tmp_path / "cache.sqlite3")

    metadata_map = {
        resolved: {
            "doi": "10.9999/wrong",
            "title": "Wrong Title",
            "authors": ["X"],
            "year": 2099,
            "source_path": resolved,
            "file_name": "paper.pdf",
            "tags": ["keepme"],
        }
    }
    # Both providers find nothing acceptable -> stored DOI rejected, no replacement.
    fake_client = _FakeClient(MetadataEnrichmentConfig(), doi_work=None, title_work=None)
    monkeypatch.setattr(
        enrichment_module, "_build_provider_clients", lambda cfg: {"crossref": fake_client}
    )
    target = EnrichmentTarget(
        path=pdf, metadata={"file_name": "paper.pdf"}, text="Real Title Here\n\nbody"
    )

    summary = enrich_targets(config, [target], metadata_map=metadata_map, reverify=True)

    assert summary.cleared_files == 1
    entry = metadata_map[resolved]
    assert "doi" not in entry
    assert "title" not in entry
    assert "authors" not in entry
    assert "year" not in entry
    # User / file-derived fields are preserved.
    assert entry.get("tags") == ["keepme"]
    assert entry.get("file_name") == "paper.pdf"


def test_enrich_targets_does_not_clear_on_provider_failure(
    tmp_path: Path, monkeypatch
) -> None:
    import httpx

    from rag_paper import enrichment as enrichment_module

    pdf = tmp_path / "paper.pdf"
    pdf.write_text("x")
    resolved = str(pdf.resolve())

    config = AppConfig()
    config.indexing.metadata_path = str(tmp_path / "paper_metadata.json")
    config.metadata_enrichment.cache_path = str(tmp_path / "cache.sqlite3")

    metadata_map = {
        resolved: {"doi": "10.9999/x", "title": "T", "source_path": resolved, "file_name": "paper.pdf"}
    }

    class _BoomClient:
        config = MetadataEnrichmentConfig()

        def lookup_by_doi(self, doi: str):
            raise httpx.ConnectError("boom")

        def query_by_title(self, title: str):
            raise httpx.ConnectError("boom")

        def close(self) -> None:
            pass

    monkeypatch.setattr(
        enrichment_module, "_build_provider_clients", lambda cfg: {"crossref": _BoomClient()}
    )
    target = EnrichmentTarget(path=pdf, metadata={"file_name": "paper.pdf"}, text="Real Title\n\nbody")

    summary = enrich_targets(config, [target], metadata_map=metadata_map, reverify=True)

    # Transient provider failure must NOT clear existing data.
    assert summary.cleared_files == 0
    assert summary.failed_files == 1
    assert metadata_map[resolved]["doi"] == "10.9999/x"
