"""The real runner must not receive gold or silently repeat interrupted requests."""

import copy
import json

import pytest

from corecoder.rag.evaluation import fingerprint, write_json
from examples.research.run_unified_testset import run_suite
from tests.test_research import FakeKB, ScriptedLLM, answer, call, chunk
from tests.test_research_experiment_runner import configuration, task


def fixture():
    config = configuration()
    config.update(arm="single_agent", pause=0, limits=config.pop("limits_per_turn"))
    t = task()
    t.update(split="test", requires_visual=False)
    t["gold_evidence"] = [{"doc_id": "p1", "paragraph_id": "para-0", "text": chunk()["text"]}]
    kb = FakeKB([chunk()])
    kb._by_id = kb.chunks
    return config, t, kb


def test_actual_multiturn_history_and_gold_isolation(tmp_path):
    config, t, kb = fixture()
    model = ScriptedLLM([call("read_section", {"chunk_id": "c1"}), answer("FIRST_GENERATED [[c1]]"), answer("Final [[c1]]")])
    rows = run_suite([t], config, kb, None, lambda: model, {}, tmp_path)
    assert len(rows) == 1 and rows[0]["result"]["status"] == "ok"
    assert len(rows[0]["turn_results"]) == 2 and rows[0]["prior_read_ids"] == ["c1"]
    assert rows[0]["packet"]["read_chunks"][0]["chunk_id"] == "c1"
    calls = json.dumps([c["messages"] for c in model.calls])
    assert "GOLD_LABEL_NOT_FOR_MODEL" not in calls and "FIRST_GENERATED" in calls
    assert rows[0]["result"]["usage"]["model_calls"] == 3


def test_resume_retains_interrupted_failure_and_rejects_changed_config(tmp_path):
    config, t, kb = fixture()
    path = tmp_path / (fingerprint(t["task_id"])[:24] + ".json")
    write_json(path, {"task_id": t["task_id"], "arm": "single_agent", "complete": False, "turn_results": []})
    rows = run_suite([t], config, kb, None, lambda: pytest.fail("No retry"), {}, tmp_path)
    assert rows[0]["complete"] and rows[0]["inflight_usage_unknown"]
    assert rows[0]["result"]["stop_reason"] == "interrupted_inflight_job"
    changed = copy.deepcopy(config)
    changed["pause"] = 1
    with pytest.raises(ValueError, match="Configuration/source changed"):
        run_suite([t], changed, kb, None, lambda: None, {}, tmp_path)
