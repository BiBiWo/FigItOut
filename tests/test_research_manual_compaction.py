"""Manual compression must not lose source provenance or mutate failed sessions."""

import copy
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from corecoder.rag.research import ResearchRunner
from corecoder.rag.web import create_app
from tests.test_research import FakeKB, ScriptedLLM, answer


def seeded_runner(model):
    runner = ResearchRunner(FakeKB(), model, doc_id="p1", upstream_features=True)
    runner._register([runner.kb.read("c1")])
    runner.user_questions = [f"Research topic {i}" for i in range(4)]
    runner.agent.messages = [
        message
        for i in range(4)
        for message in (
            {"role": "user", "content": f"Research topic {i}: " + "Detailed paper discussion. " * 100},
            {
                "role": "assistant",
                "content": ("Read evidence [[c1]]. " if i < 2 else "Recent discussion. ") + "Earlier analysis. " * 100,
            },
        )
    ]
    runner.agent._todo.execute([{"content": "Compare mechanisms", "status": "pending"}])
    return runner


def test_manual_compaction_preserves_original_questions_evidence_runtime_and_recent_messages():
    runner = seeded_runner(ScriptedLLM([answer("Earlier research concerned paper p1."), answer()]))
    questions, evidence, state = copy.deepcopy((runner.user_questions, runner.evidence, runner.state))
    tail = copy.deepcopy(runner.agent.messages[-4:])
    result = runner.compact_history()
    assert result["status"] == "compacted" and result["after_tokens"] < result["before_tokens"]
    assert result["usage"]["model_calls"] == 1
    assert runner.agent.messages[-4:] == tail
    assert (runner.user_questions, runner.evidence, runner.state) == (questions, evidence, state)
    assert result["cited_ids"] == ["c1"]
    assert all("[[c1]]" not in m.get("content", "") for m in runner.agent.messages)
    assert runner.agent._todo._tasks[0]["status"] == "pending"
    # Compression has its own accounted operation; the next real question starts a fresh budget.
    result = runner.run("What accuracy?")
    assert result["status"] == "ok" and result["usage"]["model_calls"] == 1


@pytest.mark.parametrize("response", [TimeoutError("private-provider-detail"), answer(""), answer("too long " * 10000)])
def test_manual_compaction_failure_or_longer_summary_preserves_history(response):
    runner = seeded_runner(ScriptedLLM([response]))
    before = copy.deepcopy(runner.agent.messages)
    result = runner.compact_history()
    assert result["status"] in ("error", "unchanged")
    assert runner.agent.messages == before
    assert "private-provider-detail" not in json.dumps(result)


def test_manual_compaction_short_history_skips_api_and_budget_failure_cannot_use_extraction_fallback():
    runner = ResearchRunner(FakeKB(), ScriptedLLM([]))
    assert runner.compact_history()["reason"] == "short_history"
    assert not runner.llm.calls
    runner = seeded_runner(ScriptedLLM([]))
    runner.max_total_tokens = 100
    before = copy.deepcopy(runner.agent.messages)
    result = runner.compact_history()
    assert result["status"] == "stopped" and result["reason"] == "token_limit"
    assert not runner.llm.calls and runner.agent.messages == before


def test_web_manual_compaction_uses_selected_model_saves_snapshot_and_keeps_historical_citations(tmp_path):
    original = seeded_runner(ScriptedLLM([]))
    sid = "a" * 32
    path = tmp_path / f"{sid}.json"
    original.save(path)
    before = path.read_bytes()
    model = ScriptedLLM([answer("Earlier paper discussion preserved.")])
    app = create_app(
        original.kb,
        lambda: ScriptedLLM([]),
        tmp_path,
        model_choices={
            "ds_reasoner": {"name": "deepseek-reasoner", "factory": lambda: model},
        },
    )
    client = TestClient(app)
    assert client.post(f"/api/sessions/{sid}/compact", json={"model": "unknown"}).status_code == 422
    result = client.post(f"/api/sessions/{sid}/compact", json={"model": "ds_reasoner"}).json()
    assert result["status"] == "compacted" and result["model_name"] == "deepseek-reasoner"
    assert len(model.calls) == 1
    assert next(tmp_path.glob(f"{sid}.*.before-compact.json")).read_bytes() == before
    saved = json.loads(path.read_text())
    assert saved["user_questions"] == original.user_questions and saved["evidence"] == original.evidence
    assert client.get(f"/api/sessions/{sid}/citations/c1").status_code == 200
    assert len(list(tmp_path.glob(f"{sid}.*.compact.json"))) == 1


def test_web_failed_compaction_keeps_session_bytes_and_releases_slot(tmp_path):
    original = seeded_runner(ScriptedLLM([]))
    sid = "b" * 32
    path = tmp_path / f"{sid}.json"
    original.save(path)
    before = path.read_bytes()
    client = TestClient(create_app(original.kb, lambda: ScriptedLLM([TimeoutError("private")]), tmp_path))
    result = client.post(f"/api/sessions/{sid}/compact", json={}).json()
    assert result["status"] == "error" and path.read_bytes() == before
    assert not list(tmp_path.glob("*.before-compact.json"))
    assert client.get(f"/api/sessions/{sid}").status_code == 200


def test_web_compaction_blocks_simultaneous_ask_and_compact(tmp_path):
    entered, release = threading.Event(), threading.Event()

    def blocking(_):
        entered.set()
        assert release.wait(5)
        return answer("Earlier paper discussion.")

    original = seeded_runner(ScriptedLLM([]))
    sid = "c" * 32
    original.save(tmp_path / f"{sid}.json")
    client = TestClient(create_app(original.kb, lambda: ScriptedLLM([blocking]), tmp_path))
    with ThreadPoolExecutor() as pool:
        future = pool.submit(client.post, f"/api/sessions/{sid}/compact", json={})
        try:
            assert entered.wait(5)
            assert client.post(f"/api/sessions/{sid}/ask", json={"question": "q"}).status_code == 409
            assert client.post(f"/api/sessions/{sid}/compact", json={}).status_code == 409
        finally:
            release.set()
        assert future.result().json()["status"] == "compacted"
    assert client.get(f"/api/sessions/{sid}").status_code == 200
