"""Experiment integrity and real-history execution, without live model requests."""

import copy
import json

import pytest

from corecoder.rag.evaluation import fingerprint, review_packet, write_json
from examples.research import run_evaluation as experiment
from tests.test_research import FakeKB, ScriptedLLM, answer, call, chunk
from tests.test_research_team import RoleLLM


def configuration():
    return {
        "limits_per_turn": {
            "max_calls": 20,
            "max_tool_calls": 36,
            "max_rounds": 10,
            "max_seconds": 10,
            "max_total_tokens": 20000,
            "max_output_tokens": 512,
            "top_k": 5,
        },
        "features": {"query_rewrite": False, "citation_repair": False, "memory_enabled": False},
    }


def task():
    return {
        "task_id": "dialog",
        "split": "dev",
        "task_type": "multi_turn",
        "doc_ids": ["p1"],
        "turns": [{"role": "user", "content": "First question"}, {"role": "user", "content": "Followup question"}],
        "question": "Followup question",
        "score_eligible": True,
        "expected_points": ["GOLD_LABEL_NOT_FOR_MODEL"],
        "gold_evidence": [{"doc_id": "p1", "paragraph_id": "p0"}],
        "unanswerable": False,
    }


def test_all_turns_use_generated_history_labels_are_not_injected_and_usage_is_summed(tmp_path):
    models = [
        ScriptedLLM([answer("FIRST_GENERATED [[c1]]"), answer("Final [[c1]]")]),
        ScriptedLLM([call("read_section", {"chunk_id": "c1"}), answer("FIRST_GENERATED [[c1]]"), answer("Final [[c1]]")]),
    ]
    created = []

    def factory():
        model = models[len(created)]
        created.append(model)
        return model

    predictions = experiment.run_jobs([task()], configuration(), FakeKB([chunk()]), factory, tmp_path, "dev", pause=0)
    assert len(predictions) == 2
    for prediction in predictions:
        assert len(prediction["turn_results"]) == 2
        assert prediction["result"]["status"] == "ok"
        assert prediction["prior_read_ids"] == ["c1"]
        assert prediction["result"]["usage"]["model_calls"] == sum(
            t["result"]["usage"]["model_calls"] for t in prediction["turn_results"]
        )
    for model in models:
        requests = json.dumps([c["messages"] for c in model.calls])
        assert "GOLD_LABEL_NOT_FOR_MODEL" not in requests
        assert "FIRST_GENERATED" in requests
    experiment.run_jobs(
        [task()], configuration(), FakeKB([chunk()]), lambda: pytest.fail("do not retry terminal jobs"), tmp_path, "dev", pause=0
    )


def test_interrupted_jobs_are_retained_as_failures_without_repeating_requests(tmp_path):
    config = configuration()
    config["features"]["query_rewrite"] = False
    predictions = experiment.run_jobs([task()], config, FakeKB([chunk()]), lambda: ScriptedLLM([]), tmp_path, "dev", pause=0)
    path = tmp_path / (fingerprint(["dialog", "fixed_rag"])[:24] + ".json")
    partial = predictions[0]
    partial["complete"] = False
    write_json(path, partial)
    resumed = experiment.run_jobs(
        [task()], config, FakeKB([chunk()]), lambda: pytest.fail("must not retry in-flight job"), tmp_path, "dev", pause=0
    )
    assert resumed[0]["result"]["stop_reason"] == "interrupted_inflight_job"
    assert resumed[0]["inflight_usage_unknown"]
    changed = copy.deepcopy(config)
    changed["limits_per_turn"]["max_calls"] = 24
    with pytest.raises(ValueError, match="different configuration"):
        experiment.run_jobs([task()], changed, FakeKB([chunk()]), lambda: None, tmp_path, "dev", pause=0)


def test_team_is_cross_paper_only_and_final_evidence_belongs_to_verifier(tmp_path, monkeypatch):
    assert [arm for _, arm in experiment.jobs_for([task()])] == ["fixed_rag", "single_agent"]
    cross = task()
    cross.update(task_type="cross_document", doc_ids=["p1", "p2"])
    cross["turns"] = cross["turns"][-1:]
    monkeypatch.setattr(experiment, "ARMS", ("multi_agent",))
    kb = FakeKB([chunk(), chunk("c2", "p2")])
    prediction = experiment.run_jobs([cross], configuration(), kb, RoleLLM, tmp_path, "dev", pause=0)[0]
    assert prediction["result"]["status"] == "ok"
    packet = review_packet(cross, prediction, {"c1": kb.read("c1"), "c2": kb.read("c2")})
    assert packet["first_search_ids"] is None and packet["all_search_ids"] is None
    assert set(packet["valid_citation_ids"]) == {"c1", "c2"}
    assert len(prediction["result"]["roles"]) == 4
    assert prediction["result"]["team_trace"][-1]["event"] == "team_end"


def test_holdout_needs_frozen_selection_and_cannot_be_truncated(tmp_path):
    with pytest.raises(ValueError, match="frozen configuration"):
        experiment.validate_snapshot({"version": "segmentation-text-e2e-v1", "arms": list(experiment.ARMS)}, "holdout")
    with pytest.raises(ValueError, match="cannot be truncated"):
        experiment.run_jobs([], {}, None, lambda: pytest.fail("no model"), tmp_path, "holdout", max_jobs=1)


def test_execution_pacing_is_bound_to_snapshot_before_any_model_or_output(tmp_path):
    config = {"execution": {"pause_between_jobs_seconds": 10}}
    assert experiment.resolve_pause(config) == 10
    with pytest.raises(ValueError, match="Pacing differs"):
        experiment.run_jobs([], config, None, lambda: pytest.fail("no model"), tmp_path / "unused", "dev", pause=6)
    assert not (tmp_path / "unused").exists()


def test_changed_source_or_reference_assistant_history_rejected_before_models(tmp_path):
    source = tmp_path / "source.py"
    source.write_text("initial")
    root = tmp_path / "index"
    (root / "generations" / "g").mkdir(parents=True)
    (root / "CURRENT").write_text("g")
    write_json(root / "generations/g/manifest.json", {"embedding": "fixed"})
    tasks = tmp_path / "dev.jsonl"
    tasks.write_text(json.dumps(task()) + "\n")
    config = {
        "version": "segmentation-text-e2e-v1",
        "arms": list(experiment.ARMS),
        "index": str(root),
        "index_manifest": {"embedding": "fixed"},
        "files_sha256": {str(source): experiment.file_hash(source)},
        "task_paths": {"dev": str(tasks)},
    }
    assert experiment.validate_snapshot(config, "dev")[0]["task_id"] == "dialog"
    source.write_text("changed")
    with pytest.raises(ValueError, match="source changed"):
        experiment.validate_snapshot(config, "dev")
    config["files_sha256"][str(source)] = experiment.file_hash(source)
    contaminated = task()
    contaminated["turns"].insert(1, {"role": "assistant", "content": "REFERENCE_GOLD"})
    tasks.write_text(json.dumps(contaminated) + "\n")
    with pytest.raises(ValueError, match="reference assistant"):
        experiment.validate_snapshot(config, "dev")


def test_freeze_requires_matching_complete_development_answer_reviews(tmp_path):
    from corecoder.rag.evaluation import write_jsonl

    config = configuration()
    run = tmp_path / "run"
    run.mkdir()
    cross = task()
    cross.update(task_id="t", task_type="cross_document", doc_ids=["p1", "p2"])
    write_jsonl(tmp_path / "dev.jsonl", [cross])
    config["task_paths"] = {"dev": str(tmp_path / "dev.jsonl")}
    write_json(
        run / "run.json",
        {
            "split": "dev",
            "config_sha256": fingerprint(config),
            "tasks_sha256": fingerprint([cross]),
            "expected_jobs": [["t", a] for a in experiment.ARMS],
        },
    )
    predictions = [{"task_id": "t", "arm": a, "complete": True} for a in experiment.ARMS]

    write_jsonl(run / "predictions.jsonl", predictions)
    review = tmp_path / "review.json"
    report = {
        "source_predictions_sha256": fingerprint(predictions),
        "rows": [{"task_id": "t", "arm": a, "metrics": {"reviewed": True}} for a in experiment.ARMS],
        "arms": {a: {"complete_predictions": True, "complete_answer_review": False} for a in experiment.ARMS},
    }
    write_json(review, report)
    with pytest.raises(ValueError, match="answer reviews"):
        experiment.freeze_config(config, run, review)
    for arm in report["arms"].values():
        arm["complete_answer_review"] = True
    write_json(review, report)
    frozen = experiment.freeze_config(config, run, review)
    assert frozen["stage"] == "frozen" and frozen["freeze_evidence"]["sha256"] == experiment.file_hash(review)
    write_jsonl(run / "predictions.jsonl", predictions[:1])
    with pytest.raises(ValueError, match="complete matching development"):
        experiment.freeze_config(config, run, review)
