import io

from click.testing import CliRunner
from rich.console import Console

from rag_paper.cli import cli
from rag_paper.embeddings import OllamaEmbeddingProvider
from rag_paper.indexer import IndexProgress
from rag_paper.progress import index_display, index_panel


def test_import_panel_handles_markup_and_narrow_terminals():
    event = IndexProgress("Embedding", "[draft]查找.pdf", 2, 4, 14, 23)
    for width in (48, 88):
        stream = io.StringIO()
        console = Console(file=stream, width=width)
        console.print(index_panel(event, 65))
        text = stream.getvalue()
        assert "50%" in text and "60%" in text and "01:05" in text
        assert "[draft]查找.pdf" in text


def test_import_display_skips_nonterminal_and_empty_plan():
    stream = io.StringIO()
    with index_display(Console(file=stream), True) as report:
        assert report is None
    tty = Console(file=stream, force_terminal=True)
    with index_display(tty, False) as report:
        assert report is None
    with index_display(tty, True) as report:
        assert report
    assert not stream.getvalue()


def test_ollama_reports_vectors_before_final_request(monkeypatch):
    requests = []

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"embedding": [float(len(requests))]}

    def post(self, url, json):
        requests.append(json["prompt"])
        return Response()

    monkeypatch.setattr("httpx.Client.post", post)
    provider = OllamaEmbeddingProvider("http://localhost", "test", 5)
    data = provider.iter_embeddings(["first", "second"])
    assert next(data) == [1.0] and requests == ["first"]
    assert list(data) == [[2.0]]
    assert provider.embed_texts(["third"]) == [[3.0]]


def test_cli_auto_confirm_and_no_progress(tmp_path, monkeypatch):
    import rag_paper.cli as module

    def fake_submit(config, request, *, progress, prompt):
        assert request["yes"] and request["action"] == "index"
        if progress:
            progress(
                dict(
                    stage="Embedding", file_name="a.pdf", processed=0, total=1, embedded=1, chunks=3
                )
            )
        return dict(indexed_files=1, skipped_files=0, chunks=3)

    monkeypatch.setattr(module, "submit", fake_submit)
    monkeypatch.setattr(
        module, "Console", lambda **kw: Console(**kw, force_terminal=True, width=80)
    )
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    for flags in ([], ["--no-progress"]):
        result = runner.invoke(cli, ["index", "--yes", *flags])
        assert result.exit_code == 0, result.exception
        assert ("a.pdf" in result.output) == (not flags)
        assert "Index Summary" in result.output


def test_scroll_window_and_no_progress(tmp_path, monkeypatch):
    import rag_paper.cli as module
    from rag_paper.logging import logger

    def fake_index(*args, **kwargs):
        from rag_paper.indexer import IndexSummary

        assert kwargs["skip_enrichment"]
        kwargs["on_progress"](IndexProgress("Metadata", "demo.pdf", 0, 1))
        for i in range(7):
            logger.info("metadata.provider_no_match", file=f"test{i}.pdf", provider="crossref")
        logger.info(
            "metadata.title_similarity_below_threshold",
            file="示例.pdf",
            provider="crossref",
            similarity=0.576,
            threshold=0.6,
        )
        kwargs["on_progress"](IndexProgress("Processed", "demo.pdf", 1, 1))
        return IndexSummary(1, 0, 1)

    monkeypatch.setattr("rag_paper.admin_jobs.run_indexing", fake_index)
    monkeypatch.setattr(
        module, "Console", lambda **kw: Console(**kw, force_terminal=True, width=100)
    )
    monkeypatch.chdir(tmp_path)
    for flags in ([], ["--no-progress"]):
        result = CliRunner().invoke(cli, ["index", "--yes", "--skip-enrichment", *flags])
        assert result.exit_code == 0, result.exception
        if flags:
            assert '"event": "metadata.title_similarity_below_threshold"' in result.output
            assert "Import" not in result.output
        else:
            assert "title mismatch 0.576 < 0.6" in result.output
            assert '"event":' not in result.output
        assert "示例.pdf" in result.output


def test_window_has_constant_height_and_only_last_five_lines():
    def render(event):
        stream = io.StringIO()
        Console(file=stream, width=72).print(index_panel(event, 0))
        return stream.getvalue().splitlines()

    frames = [
        render(IndexProgress("Scanned", "", 0, 0)),
        render(IndexProgress("Parsing", "demo.pdf", 0, 1, log_lines=("first",))),
        render(
            IndexProgress("Embedding", "demo.pdf", 0, 1, 1, 2, tuple(f"line-{n}" for n in range(8)))
        ),
        render(IndexProgress("Syncing", "", 1, 1, log_lines=("long" * 100,))),
    ]
    assert len({len(frame) for frame in frames}) == 1
    assert "first" in frames[1][-2]
    assert all(f"line-{i}" in row for i, row in enumerate(frames[2][-6:-1], 3))
    assert "line-2" not in "".join(frames[2])


def test_metadata_refresh_and_scan_only_show_compact_tail(tmp_path, monkeypatch):
    import rag_paper.cli as module
    from rag_paper.indexer import IndexSummary
    from rag_paper.logging import logger

    def scan(*args, **kwargs):
        for n in range(12):
            logger.info("index.skip_existing", file=f"skipped-{n}.pdf")
        return IndexSummary(0, 12, 0)

    monkeypatch.setattr("rag_paper.admin_jobs.run_indexing", scan)
    monkeypatch.setattr(
        module, "Console", lambda **kw: Console(**kw, force_terminal=True, width=90)
    )
    monkeypatch.chdir(tmp_path)
    for flags, expected in [
        ([], "skipped-11.pdf"),
        (["--update-metadata-only"], "index.metadata_refresh"),
    ]:
        result = CliRunner().invoke(cli, ["index", "--yes", *flags])
        assert result.exit_code == 0, result.exception
        assert expected in result.output and '"event":' not in result.output
        assert "skipped-6.pdf" not in result.output
