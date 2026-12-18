import json

import pytest

from corecoder.rag.cli import main


def test_ingest_persists_pinned_reranker_without_loading_it_and_rejects_partial_settings(tmp_path, capsys):
    from corecoder.rag.reranking import DEFAULT_MODEL, DEFAULT_REVISION

    source = tmp_path / "notes.md"
    source.write_text("# Method\n\nAn efficient memory mechanism.")
    index = tmp_path / "kb"
    common = ["--backend", "offline", "--index", str(index)]
    assert main(["ingest", str(source), *common, "--structure-only", "--default-reranker", DEFAULT_MODEL]) == 0
    capsys.readouterr()
    current = (index / "CURRENT").read_text().strip()
    manifest = json.loads((index / "generations" / current / "manifest.json").read_text())
    assert manifest["retrieval_profile"]["default_reranker_revision"] == DEFAULT_REVISION
    assert main(["ingest", str(source), *common, "--reranker-revision", "unused"]) == 2
    assert (index / "CURRENT").read_text().strip() == current


def test_cli_ingest_restart_search_and_memory(tmp_path, capsys):
    source = tmp_path / "notes.md"
    source.write_text(
        "# Segmentation\n\nBoundary supervision preserves small objects.\n\n# Classification\n\nClassification predicts one label.\n"
    )
    index = tmp_path / "kb"
    common = ["--backend", "offline", "--index", str(index)]
    assert main(["ingest", str(source), *common, "--chunk-tokens", "100"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["documents"] == 1
    assert result["chunks"] == 2
    assert result["embedding_backend"] == "offline"
    assert main(["search", "boundary supervision", *common, "--mode", "bm25"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert "Boundary" in result["results"][0]["text"]
    assert main(["info", *common]) == 0
    assert len(json.loads(capsys.readouterr().out)["documents"]) == 1
    db = str(tmp_path / "memory.sqlite")
    assert main(["memory", "put", "--db", db, "--name", "focus", "--text", "small objects"]) == 0
    capsys.readouterr()
    assert main(["memory", "get", "--db", db, "--name", "focus"]) == 0
    assert json.loads(capsys.readouterr().out)["text"] == "small objects"


@pytest.fixture
def built_index(tmp_path, capsys):
    source = tmp_path / "notes.md"
    source.write_text("# Evidence\n\nA document about methods.")
    assert main(["ingest", str(source), "--backend", "offline", "--index", str(tmp_path / "kb")]) == 0
    capsys.readouterr()


@pytest.mark.parametrize("command", [["ask", "q", "--mode", "fixed", "--backend", "offline"], ["serve"], ["search", "q"]])
def test_missing_index_stops_before_model_setup(tmp_path, monkeypatch, capsys, command):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("corecoder.rag.config.make_embedder", lambda *a: pytest.fail("download before index check"))
    monkeypatch.setattr("corecoder.rag.cli.make_embedder", lambda *a: pytest.fail("download before index check"))
    assert main([*command, "--index", "missing"]) == 2
    assert "figitout ingest" in capsys.readouterr().err
    assert not (tmp_path / "missing").exists()


def test_cli_reports_incomplete_configuration_without_key(built_index, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for key in ["EVIDENCEDESK_API_KEY", "SJTU_API_KEY", "OPENAI_API_KEY"]:
        monkeypatch.delenv(key, raising=False)
    assert main(["ask", "question", "--backend", "offline", "--index", str(tmp_path / "kb")]) == 2
    assert "Configure" in capsys.readouterr().err


def test_cli_memory_requires_name(tmp_path, capsys):
    assert main(["memory", "delete", "--db", str(tmp_path / "notes")]) == 2
    assert "--name" in capsys.readouterr().err


def test_compare_propagates_failed_arm(built_index, tmp_path, monkeypatch, capsys):
    from corecoder.rag.config import ResearchConfig
    from corecoder.rag.research import ResearchRunner

    monkeypatch.setenv("EVIDENCEDESK_API_KEY", "test-only")
    monkeypatch.setenv("EVIDENCEDESK_MODEL", "test-model")
    monkeypatch.setattr(ResearchConfig, "make_llm", lambda self: object())
    monkeypatch.setattr(ResearchRunner, "run", lambda self, question: {"status": "error"})
    assert main(["compare", "q", "--backend", "offline", "--index", str(tmp_path / "kb")]) == 1
    assert json.loads(capsys.readouterr().out)["comparison"]["agent"]["status"] == "error"


def test_cli_tool_budget_reaches_real_runners_and_preserves_defaults(built_index, tmp_path, monkeypatch, capsys):
    from corecoder.rag.config import ResearchConfig
    from corecoder.rag.research import ResearchRunner
    from corecoder.rag.team import TeamResearchRunner

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EVIDENCEDESK_API_KEY", "test-only")
    monkeypatch.setenv("EVIDENCEDESK_MODEL", "test-model")
    monkeypatch.setattr(ResearchConfig, "make_llm", lambda self: object())
    seen = []

    def run(self, question, *args):
        seen.append(self.max_tool_calls)
        return {"status": "ok"}

    monkeypatch.setattr(ResearchRunner, "run", run)
    monkeypatch.setattr(TeamResearchRunner, "run", run)
    common = ["--backend", "offline", "--index", str(tmp_path / "kb")]
    cases = [
        (["ask", "q", "--basic-tools"], [24]),
        (["ask", "q", "--basic-tools", "--max-tool-calls", "36"], [36]),
        (["compare", "q", "--max-tool-calls", "36"], [36, 36]),
        (["team", "q", "--doc-ids", "a", "b"], [60]),
        (["team", "q", "--doc-ids", "a", "b", "--max-tool-calls", "48"], [48]),
    ]
    for args, expected in cases:
        seen.clear()
        assert main([*args, *common]) == 0
        capsys.readouterr()
        assert seen == expected
    seen.clear()
    assert main(["ask", "q", "--basic-tools", "--max-tool-calls", "0", *common]) == 2
    assert not seen
    assert "positive integer" in capsys.readouterr().err
