"""Local retrieval probes must exclude labels and preserve failed attempts on resume."""

import copy

import pytest

from examples.research.check_unified_retrieval import run_retrieval
from tests.test_research import FakeKB, chunk
from tests.test_research_experiment_runner import task


def test_local_retrieval_only_receives_original_history_and_keeps_failure(tmp_path):
    t = task()
    t.update(language="en")
    c = chunk()
    t["gold_evidence"] = [{"doc_id": "p1", "paragraph_id": "para-0", "text": c["text"]}]

    class BrokenKB(FakeKB):
        def search(self, query, **kwargs):
            assert "GOLD_LABEL_NOT_FOR_MODEL" not in query
            assert all(turn["content"] in query for turn in t["turns"])
            raise RuntimeError("controlled local failure")

    kb = BrokenKB([c])
    kb._by_id = kb.chunks
    report = run_retrieval([t], kb, tmp_path)
    assert report["complete"] and report["provider_attempts"] == 0
    assert report["metrics"]["hit_at_5"] == {"mean": 0, "n": 1}
    assert report["failures"] == [t["task_id"]]
    kb.search = lambda *a, **kw: pytest.fail("Do not replace a retained failure")
    assert run_retrieval([t], kb, tmp_path) == report
    changed = copy.deepcopy(t)
    changed["question"] = "changed"
    with pytest.raises(ValueError, match="changed"):
        run_retrieval([changed], kb, tmp_path)
