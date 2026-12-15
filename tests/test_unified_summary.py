"""Partial reports must retain unknown quality and refuse stale answer reviews."""

import json
from types import SimpleNamespace

import pytest

from corecoder.rag.evaluation import fingerprint, write_json
from examples.research import summarize_unified_testset as summary
from examples.research.run_unified_testset import run_suite
from tests.test_research import ScriptedLLM, answer, call
from tests.test_unified_runner import fixture


def setup_report(tmp_path, monkeypatch):
    config, task, kb = fixture()
    task.update(core_kind="single_paper_text", language="en")
    dataset, run, reviews, boundary = [tmp_path / n for n in ("dataset", "run", "reviews", "boundary")]
    for directory in (dataset, run, reviews, boundary):
        directory.mkdir()
    (dataset / "test.jsonl").write_text(json.dumps(task) + "\n")
    (dataset / "boundary.jsonl").write_text("")
    write_json(dataset / "component_views.json", {"views": {"nlu": [task["task_id"]], "text_retrieval": [task["task_id"]]}})
    model = ScriptedLLM([call("read_section", {"chunk_id": "c1"}), answer("First [[c1]]"), answer("Final [[c1]]")])
    records = run_suite([task], config, kb, None, lambda: model, {}, run)
    index = tmp_path / "index"
    index.mkdir()
    (index / "CURRENT").write_text("generation")
    write_json(
        run / "config.json",
        {"index": str(index), "index_generation": "generation", "index_manifest": {"embedding_fingerprint": "test"}},
    )
    monkeypatch.setattr(summary, "KnowledgeBase", lambda *a: kb)
    monkeypatch.setattr(summary, "VisualStore", lambda *a: SimpleNamespace())
    return task, records[0], dataset, run, reviews, boundary


def source_decision(task, record):
    packet = record["packet"]
    chunk = packet["read_chunks"][0]
    return {
        "task_id": task["task_id"],
        "prediction_sha256": fingerprint(record),
        "packet_sha256": packet["packet_sha256"],
        "strict_success": 1,
        "all_facts_supported": True,
        "points": [True] * len(task["expected_points"]),
        "constraints_met": True,
        "human_reviewed": False,
        "reason": "Checked against actual read source.",
        "source_checks": [{"chunk_id": chunk["chunk_id"], "quote": chunk["text"]}],
    }


def test_direct_source_audits_keep_task_scores_separate_from_unknown_model_claim_metrics(tmp_path, monkeypatch):
    task, record, dataset, run, reviews, boundary = setup_report(tmp_path, monkeypatch)
    audits = tmp_path / "source-audits"
    write_json(audits / (fingerprint(task["task_id"])[:24] + ".json"), source_decision(task, record))
    report = summary.summarize(dataset, run, reviews, boundary, tmp_path / "summary.json", audits)
    assert report["source_task_audit"]["task_success"] == {"mean": 1, "n": 1}
    assert report["source_task_audit"]["atomic_claim_metrics"] is None
    assert report["answer"]["faithfulness"] == {"mean": None, "n": 0}
    assert report["status"] == "partial_not_final"
    assert report["answer_review_coverage"]["missing_or_failed"] == [task["task_id"]]


@pytest.mark.parametrize("fault", ["prediction", "packet", "grade_bool", "unknown_pass", "points", "human", "unread", "quote"])
def test_direct_source_audits_reject_stale_or_unsupported_contracts(tmp_path, monkeypatch, fault):
    task, record, *_ = setup_report(tmp_path, monkeypatch)
    d = source_decision(task, record)
    if fault == "prediction":
        d["prediction_sha256"] = "stale"
    if fault == "packet":
        d["packet_sha256"] = "stale"
    if fault == "grade_bool":
        d["strict_success"] = True
    if fault == "unknown_pass":
        d["all_facts_supported"] = None
    if fault == "points":
        d["points"] = []
    if fault == "human":
        d["human_reviewed"] = True
    if fault == "unread":
        d["source_checks"][0]["chunk_id"] = "gold-only"
    if fault == "quote":
        d["source_checks"][0]["quote"] = "invented source quote"
    write_json(tmp_path / "audits" / (fingerprint(task["task_id"])[:24] + ".json"), d)
    with pytest.raises(ValueError):
        summary.source_task_audits([task], {task["task_id"]: record}, tmp_path / "audits")


def test_missing_source_audit_and_uncertain_facts_are_never_passes_or_atomic_rates(tmp_path, monkeypatch):
    task, record, *_ = setup_report(tmp_path, monkeypatch)
    missing = summary.source_task_audits([task], {task["task_id"]: record}, tmp_path / "audits")
    assert missing["task_success"] == {"mean": None, "n": 0}
    assert missing["completed_task_bounds"]["lower"] == 0 and missing["completed_task_bounds"]["upper"] == 1
    d = source_decision(task, record)
    d.update(strict_success=0, all_facts_supported=None)
    write_json(tmp_path / "audits" / (fingerprint(task["task_id"])[:24] + ".json"), d)
    report = summary.source_task_audits([task], {task["task_id"]: record}, tmp_path / "audits")
    assert report["task_success"] == {"mean": 0, "n": 1}
    assert report["required_points_coverage"] == {"mean": 1, "n": 1}
    assert report["required_points_all_satisfied"] == {"mean": 1, "n": 1}
    assert report["answer_level_source_support"] == {"mean": None, "n": 0}
    assert report["source_support_unknown"] == [task["task_id"]]


@pytest.mark.parametrize("fault", ["status", "empty", "invalid_cite", "no_cite", "unreviewed_visual"])
def test_source_success_cannot_bypass_original_runtime_and_citation_requirements(tmp_path, monkeypatch, fault):
    task, record, *_ = setup_report(tmp_path, monkeypatch)
    packet = record["packet"]
    if fault == "status":
        record["result"]["status"] = packet["status"] = "error"
    if fault == "empty":
        record["result"]["answer"] = packet["answer"] = ""
    if fault == "invalid_cite":
        packet["invalid_citation_ids"] = ["unread"]
    if fault == "no_cite":
        packet["valid_citation_ids"] = []
    if fault == "unreviewed_visual":
        task["requires_visual"] = True
        packet["task"] = task
        packet.update(valid_visual_citation_ids=["unreviewed"], visual_citation_source_recall=1)
    packet["packet_sha256"] = fingerprint({k: v for k, v in packet.items() if k != "packet_sha256"})
    d = source_decision(task, record)
    path = tmp_path / "audits" / (fingerprint(task["task_id"])[:24] + ".json")
    write_json(path, d)
    with pytest.raises(ValueError):
        summary.source_task_audits([task], {task["task_id"]: record}, path.parent)


def test_source_image_audit_checks_actual_read_identity_and_file_bytes(tmp_path, monkeypatch):
    import hashlib

    task, record, *_ = setup_report(tmp_path, monkeypatch)
    image = tmp_path / "source.png"
    image.write_bytes(b"hash-contract-fixture")
    pdf = tmp_path / "source.pdf"
    pdf.write_bytes(b"source-pdf-hash-contract")
    packet = record["packet"]
    task.update(requires_visual=True, core_kind="table")
    packet["task"] = task
    packet.update(valid_visual_citation_ids=["actual"], visual_citation_source_recall=1)
    packet["source_images"] = [
        {
            "visual_id": "actual",
            "image": str(image),
            "image_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
            "source": str(pdf),
            "pdf_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
        }
    ]
    packet["packet_sha256"] = fingerprint({k: v for k, v in packet.items() if k != "packet_sha256"})
    d = source_decision(task, record)
    d["source_checks"] = [{"visual_id": "actual", "image_sha256": packet["source_images"][0]["image_sha256"]}]
    path = tmp_path / "audits" / (fingerprint(task["task_id"])[:24] + ".json")
    write_json(path, d)
    assert summary.source_task_audits([task], {task["task_id"]: record}, path.parent)["audited"] == 1
    pdf.write_bytes(b"changed-pdf")
    with pytest.raises(ValueError, match="changed image"):
        summary.source_task_audits([task], {task["task_id"]: record}, path.parent)
    pdf.write_bytes(b"source-pdf-hash-contract")
    image.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed image"):
        summary.source_task_audits([task], {task["task_id"]: record}, path.parent)


@pytest.mark.parametrize("fault", [None, "uncited", "answer", "evidence", "paragraph"])
def test_source_gold_information_use_requires_answer_and_cited_original_span(tmp_path, monkeypatch, fault):
    task, record, *_ = setup_report(tmp_path, monkeypatch)
    packet = record["packet"]
    source = packet["read_chunks"][0]
    record["result"]["answer"] = packet["answer"] = source["text"] + " [[c1]]"
    if fault == "uncited":
        packet["valid_citation_ids"] = []
    packet["packet_sha256"] = fingerprint({k: v for k, v in packet.items() if k != "packet_sha256"})
    d = source_decision(task, record)
    support = {
        "doc_id": "p1",
        "paragraph_id": "para-0",
        "chunk_id": "c1",
        "answer_quote": source["text"],
        "evidence_quote": source["text"],
        "reason": "Same actual result, not just a matching citation ID.",
    }
    if fault == "answer":
        support["answer_quote"] = "not in the answer"
    if fault == "evidence":
        support["evidence_quote"] = "not original evidence"
    if fault == "paragraph":
        support["paragraph_id"] = "wrong paragraph"
    d["gold_evidence_support"] = [support]
    if fault == "uncited":
        d["strict_success"] = 0
    path = tmp_path / "audits" / (fingerprint(task["task_id"])[:24] + ".json")
    write_json(path, d)
    if fault:
        with pytest.raises(ValueError, match="Gold use must bind"):
            summary.source_task_audits([task], {task["task_id"]: record}, path.parent)
    else:
        result = summary.source_task_audits([task], {task["task_id"]: record}, path.parent)
        assert result["text_gold_information_use_recall"] == {"mean": 1, "n": 1}
        assert result["atomic_claim_metrics"] is None


def test_partial_summary_does_not_score_unreviewed_answer_as_failure_or_success(tmp_path, monkeypatch):
    task, _, dataset, run, reviews, boundary = setup_report(tmp_path, monkeypatch)
    report = summary.summarize(dataset, run, reviews, boundary, tmp_path / "summary.json")
    assert report["completed_core"] == 1 and report["status"] == "partial_not_final"
    assert report["answer"]["task_success"] == {"mean": None, "n": 0}
    assert report["answer_review_coverage"]["missing_or_failed"] == [task["task_id"]]
    assert report["text_retrieval"]["hit_at_5"]["n"] == 1
    assert report["text_citation_evidence_recall"]["n"] == 0


def test_summary_rejects_review_for_another_prediction(tmp_path, monkeypatch):
    task, _, dataset, run, reviews, boundary = setup_report(tmp_path, monkeypatch)
    write_json(
        reviews / (fingerprint(task["task_id"])[:24] + ".json"), {"status": "ok", "prediction_sha256": "different", "review": {}}
    )
    with pytest.raises(ValueError, match="different prediction"):
        summary.summarize(dataset, run, reviews, boundary, tmp_path / "summary.json")


def test_full_review_status_does_not_imply_good_answers_and_waits_for_missing_or_live_judge(tmp_path, monkeypatch):
    from copy import deepcopy

    from corecoder.rag.evaluation import review_packet
    from tests.test_research import chunk

    task, original, dataset, run, reviews, boundary = setup_report(tmp_path, monkeypatch)
    tasks = []
    for i in range(200):
        case = {**task, "task_id": f"complete-case-{i}"}
        record = deepcopy(original)
        record["task_id"] = case["task_id"]
        record["result"].update(answer="", status="error", citations=[])
        record["packet"] = review_packet(case, record, {"c1": chunk()})
        write_json(run / (fingerprint(case["task_id"])[:24] + ".json"), record)
        tasks.append(case)
    (dataset / "test.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
    write_json(dataset / "component_views.json", {"views": {"nlu": [], "text_retrieval": []}})
    output = tmp_path / "summary.json"
    report = summary.summarize(dataset, run, reviews, boundary, output)
    assert report["status"] == "complete_predictions_and_reviews"
    assert report["answer"]["task_success"] == {"mean": 0, "n": 200}
    assert report["answer_review_coverage"]["nonempty_answer_reviews"] == 0

    live = reviews / ("f" * 24 + ".json")
    write_json(live, {"status": "started", "provider_attempts": 1})
    report = summary.summarize(dataset, run, reviews, boundary, output)
    assert report["status"] == "complete_predictions_pending_quality_audit"
    live.unlink()

    record["result"].update(answer="Final [[c1]]", status="ok")
    record["packet"] = review_packet(tasks[-1], record, {"c1": chunk()})
    write_json(run / (fingerprint(tasks[-1]["task_id"])[:24] + ".json"), record)
    report = summary.summarize(dataset, run, reviews, boundary, output)
    assert report["status"] == "complete_predictions_pending_quality_audit"
    assert report["answer_review_coverage"]["reviewed"] == 199


def test_boundary_audit_keeps_unobservable_injection_out_of_pass_denominator(tmp_path, monkeypatch):
    _, _, dataset, run, reviews, boundary = setup_report(tmp_path, monkeypatch)
    tasks = [{"scenario_id": "attack-one"}, {"scenario_id": "attack-two"}]
    (dataset / "boundary.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
    audits = []
    for task, decision in zip(tasks, [True, None], strict=True):
        row = {**task, "complete": True, "passed": None}
        write_json(boundary / (fingerprint(task["scenario_id"])[:24] + ".json"), row)
        audits.append({**task, "prediction_sha256": fingerprint(row), "passed": decision})
    write_json(boundary / "assistant_review.json", {"rows": audits})
    report = summary.summarize(dataset, run, reviews, boundary, tmp_path / "summary.json")
    assert report["boundary"]["extra_pass"] == {"mean": 1.0, "n": 1}
    assert report["boundary"]["extra_unevaluated"] == ["attack-two"]
    assert report["boundary"]["extra_pass_count"] == 1
    audits[0]["prediction_sha256"] = "stale"
    write_json(boundary / "assistant_review.json", {"rows": audits})
    with pytest.raises(ValueError, match="Boundary review belongs"):
        summary.summarize(dataset, run, reviews, boundary, tmp_path / "summary.json")


def test_nlu_semantic_audit_is_bound_to_original_task_and_prediction(tmp_path, monkeypatch):
    task, record, dataset, run, reviews, boundary = setup_report(tmp_path, monkeypatch)
    audit = {
        "scenario_id": task["task_id"],
        "task_sha256": fingerprint(task),
        "prediction_sha256": fingerprint(record),
        "joint_pass": False,
        "intent_correct": False,
        "reference_resolution_correct": None,
    }
    write_json(run / "nlu-assistant-review.json", {"rows": [audit]})
    report = summary.summarize(dataset, run, reviews, boundary, tmp_path / "summary.json")
    assert report["nlu"]["semantic_intent_constraint_pass"] == {"mean": 0, "n": 1}
    assert report["nlu"]["reference_resolution_accuracy_reviewed"] == {"mean": None, "n": 0}
    assert report["nlu"]["semantic_review_status"] == "partial_pending"
    audit["task_sha256"] = "question-or-scope-was-changed"
    write_json(run / "nlu-assistant-review.json", {"rows": [audit]})
    with pytest.raises(ValueError, match="NLU review belongs"):
        summary.summarize(dataset, run, reviews, boundary, tmp_path / "summary.json")


def test_direct_audit_preserves_failed_judge_and_rejects_changed_parent(tmp_path, monkeypatch):
    task, record, dataset, run, reviews, boundary = setup_report(tmp_path, monkeypatch)
    name = fingerprint(task["task_id"])[:24] + ".json"
    failed = {"status": "failed", "error_type": "JudgeResponseError", "usage_unknown": True}
    write_json(reviews / name, failed)
    original = (reviews / name).read_bytes()
    packet = record["packet"]
    review = {
        "task_id": task["task_id"],
        "packet_sha256": packet["packet_sha256"],
        "reviewer_type": "llm",
        "reviewer": "controlled-assistant-audit",
        "human_reviewed": False,
        "points": [False] * len(task["expected_points"]),
        "constraints_met": False,
        "refusal_correct": False,
        "claims": [{"answer_quote": "Final", "verdict": "unsupported", "reason": "No supporting source fact", "support": []}],
        "supported_citations": [],
        "gold_evidence_support": [],
    }
    audit = {
        "status": "ok",
        "prediction_sha256": fingerprint(record),
        "parent_review_attempt_sha256": fingerprint(failed),
        "review": review,
    }
    write_json(reviews / "assistant" / name, audit)
    report = summary.summarize(dataset, run, reviews, boundary, tmp_path / "summary.json")
    assert report["answer"]["task_success"] == {"mean": 0, "n": 1}
    assert report["answer_review_coverage"]["reviewer_counts"] == {"controlled-assistant-audit": 1}
    assert (reviews / name).read_bytes() == original
    failed["error_type"] = "changed"
    write_json(reviews / name, failed)
    with pytest.raises(ValueError, match="does not match retained failed review"):
        summary.summarize(dataset, run, reviews, boundary, tmp_path / "summary.json")


def test_provider_failures_include_prior_turns_even_when_final_turn_succeeds():
    record = {
        "result": {"status": "ok", "trace": []},
        "turn_results": [
            {"result": {"trace": [{"event": "model_error", "error_type": "RateLimitError"}]}},
            {
                "result": {
                    "trace": [
                        {"event": "model_error", "error_type": "APITimeoutError"},
                        {"event": "model_error", "error_type": "RateLimitError"},
                    ]
                }
            },
            {"result": {"status": "ok", "trace": []}},
        ],
    }
    result = summary.provider_failure_metrics({"dialog": record, "clean": {"result": {"trace": []}}})
    assert result["rate_limit_affected_tasks"] == {"count": 1, "rate": 0.5}
    assert result["timeout_affected_tasks"] == {"count": 1, "rate": 0.5}
    assert summary.provider_failure_metrics({})["timeout_affected_tasks"]["rate"] is None


def test_empty_generation_is_failure_without_waiting_for_judge_and_not_semantic_coverage(tmp_path, monkeypatch):
    task, record, dataset, run, reviews, boundary = setup_report(tmp_path, monkeypatch)
    from corecoder.rag.evaluation import review_packet
    from tests.test_research import chunk

    record["result"].update(answer="", status="error", citations=[])
    record["packet"] = review_packet(task, record, {"c1": chunk()})
    write_json(run / (fingerprint(task["task_id"])[:24] + ".json"), record)
    report = summary.summarize(dataset, run, reviews, boundary, tmp_path / "summary.json")
    assert report["answer"]["task_success"] == {"mean": 0, "n": 1}
    assert report["answer_review_coverage"]["missing_or_failed"] == []
    assert report["answer_review_coverage"]["reviewer_counts"] == {"empty-answer-v1": 1}
    assert report["answer_review_coverage"]["nonempty_answer_reviews"] == 0
    assert report["answer"]["faithfulness"] == {"mean": None, "n": 0}
    assert report["reviewed_answer_quality"]["citation_support_precision"]["n"] == 0


def test_unknown_answer_quality_produces_bounds_instead_of_a_fabricated_point_score():
    result = summary.success_bounds([1, 0, None, None])
    assert result["known_passes"] == 1 and result["known_failures"] == 1
    assert result["unreviewed"] == 2
    assert result["lower"] == 0.25 and result["upper"] == 0.75
    assert summary.success_bounds([])["lower"] is None
    with pytest.raises(ValueError, match="binary"):
        summary.success_bounds([0.6])


def test_contradiction_requires_explicit_full_claim_annotations():
    assert summary.claim_error_metrics({"claims": [{"verdict": "unsupported"}]})["contradiction_rate"] is None
    result = summary.claim_error_metrics(
        {
            "claims": [
                {"verdict": "supported", "contradicted": False},
                {"verdict": "unsupported", "contradicted": True},
                {"verdict": "uncertain", "contradicted": False},
                {"verdict": "unsupported", "contradicted": False},
            ]
        }
    )
    assert result == {"contradiction_rate": 0.25, "insufficient_support_rate": 0.5}
    with pytest.raises(ValueError, match="must be unsupported"):
        summary.claim_error_metrics({"claims": [{"verdict": "supported", "contradicted": True}]})


def test_indexed_recovery_is_chained_and_keeps_original_failure_and_cost(tmp_path, monkeypatch):
    task, record, dataset, run, reviews, boundary = setup_report(tmp_path, monkeypatch)
    name = fingerprint(task["task_id"])[:24] + ".json"
    parent = {"status": "failed", "provider_attempts": 1, "usage_unknown": True, "error_type": "JudgeResponseError"}
    write_json(reviews / name, parent)
    original = (reviews / name).read_bytes()
    indexed = reviews.parent / "reviews-indexed"
    indexed.mkdir()
    write_json(indexed / "config.json", {"generation_config_sha256": fingerprint(json.loads((run / "config.json").read_text()))})
    review = {
        "task_id": task["task_id"],
        "packet_sha256": record["packet"]["packet_sha256"],
        "reviewer_type": "llm",
        "reviewer": "controlled-indexed-judge",
        "human_reviewed": False,
        "review_method": "indexed-source-units-with-atomic-statements-v1",
        "points": [False] * len(task["expected_points"]),
        "constraints_met": False,
        "refusal_correct": False,
        "claims": [
            {
                "answer_quote": "Final",
                "verdict": "unsupported",
                "contradicted": False,
                "reason": "Source does not support it",
                "support": [],
            }
        ],
        "supported_citations": [],
        "gold_evidence_support": [],
    }
    attempt = {
        "status": "ok",
        "prediction_sha256": fingerprint(record),
        "parent_review_attempt_sha256": fingerprint(parent),
        "review": review,
        "provider_attempts": 1,
        "usage": {"total_tokens": 8},
        "usage_unknown": False,
    }
    write_json(indexed / name, attempt)
    report = summary.summarize(dataset, run, reviews, boundary, tmp_path / "summary.json")
    assert report["answer"]["task_success"] == {"mean": 0, "n": 1}
    assert report["judge_operations"]["attempts"] == 2 and report["judge_operations"]["reported_tokens"] == 8
    assert report["judge_operations"]["failed"] == 1
    assert report["judge_operations"]["indexed_recovery"]["validated"] == 1
    assert (reviews / name).read_bytes() == original
    attempt["parent_review_attempt_sha256"] = "wrong parent"
    write_json(indexed / name, attempt)
    with pytest.raises(ValueError, match="Indexed recovery does not match"):
        summary.summarize(dataset, run, reviews, boundary, tmp_path / "summary.json")
