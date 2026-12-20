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
    from rag_paper.indexer import IndexSummary

    def fake_index(config, *, on_progress, confirm_plan, **kwargs):
        assert confirm_plan is None
        if on_progress:
            on_progress(IndexProgress("Embedding", "a.pdf", 0, 1, 1, 3))
        return IndexSummary(1, 0, 3)

    monkeypatch.setattr(module, "run_indexing", fake_index)
    monkeypatch.setattr(module, "_record_index_update", lambda *args, **kwargs: None)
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
