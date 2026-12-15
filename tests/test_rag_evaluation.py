import copy
from types import SimpleNamespace

import pytest

from corecoder.rag.evaluation import (
    evaluate,
    judge_packet,
    retrieval_metrics,
    review_packet,
    score_packet,
    validate_review,
)


def test_prior_searches_contribute_to_cumulative_recall_without_replacing_last_turn_search(fixture):
    _, task, prediction, _, _ = fixture
    chunks = {
        "a": {"chunk_id": "a", "doc_id": "d", "paragraph_ids": ["p1"], "source_version": "v", "text": "VQA is used."},
        "b": {"chunk_id": "b", "doc_id": "d", "paragraph_ids": ["p2"], "source_version": "v", "text": "GeoQA is used."},
    }
    prediction = copy.deepcopy(prediction)
    prediction["result"]["trace"] = [
        {"event": "tool_end", "tool": "search_documents", "result_ids": ["a"]},
        {"event": "tool_end", "tool": "read_section", "result_ids": ["a"]},
    ]
    prediction.update(prior_search_ids=["b"], prior_read_ids=["b"])
    packet = review_packet(task, prediction, chunks)
    assert packet["first_search_ids"] == ["a"] and packet["all_search_ids"] == ["a", "b"]
    prediction["prior_search_ids"] = ["unknown"]
    with pytest.raises(ValueError, match="Unknown/stale"):
        review_packet(task, prediction, chunks)


@pytest.fixture
def fixture():
    chunks = {
        "a": {"chunk_id": "a", "doc_id": "d", "paragraph_ids": ["p1"], "source_version": "v", "text": "VQA is used."},
        "b": {"chunk_id": "b", "doc_id": "d", "paragraph_ids": ["p2"], "source_version": "v", "text": "GeoQA is used."},
        "a2": {"chunk_id": "a2", "doc_id": "d", "paragraph_ids": ["p1"], "source_version": "v", "text": "VQA"},
    }
    task = {
        "task_id": "t",
        "task_type": "single_document",
        "question": "Which datasets?",
        "expected_points": ["VQA and GeoQA"],
        "unanswerable": False,
        "gold_evidence": [
            {"doc_id": "d", "paragraph_id": "p1", "text": "VQA is used."},
            {"doc_id": "d", "paragraph_id": "p2", "text": "GeoQA is used."},
        ],
    }
    prediction = {
        "task_id": "t",
        "arm": "agent",
        "result": {
            "status": "ok",
            "answer": "VQA [[a]] and GeoQA [[b]].",
            "citations": copy.deepcopy(list(chunks.values())[:2]),
            "trace": [
                {"event": "tool_end", "tool": "search_documents", "result_ids": ["a", "a2"]},
                {"event": "tool_end", "tool": "search_documents", "result_ids": ["b"]},
                {"event": "tool_end", "tool": "read_section", "result_ids": ["a", "b"]},
            ],
        },
    }
    packet = review_packet(task, prediction, chunks)
    review = {
        "task_id": "t",
        "arm": "agent",
        "packet_sha256": packet["packet_sha256"],
        "reviewer": "test",
        "reviewer_type": "human",
        "points": [True],
        "constraints_met": True,
        "refusal_correct": False,
        "claims": [
            {
                "answer_quote": name,
                "verdict": "supported",
                "reason": "original text",
                "support": [{"chunk_id": cid, "quote": name}],
            }
            for name, cid in [("VQA", "a"), ("GeoQA", "b")]
        ],
        "supported_citations": [{"chunk_id": cid, "reason": "dataset stated"} for cid in ["a", "b"]],
        "gold_evidence_support": [
            {
                "doc_id": "d",
                "paragraph_id": pid,
                "chunk_id": cid,
                "answer_quote": name,
                "evidence_quote": name,
                "reason": "used in answer",
            }
            for pid, cid, name in [("p1", "a", "VQA"), ("p2", "b", "GeoQA")]
        ],
    }
    return chunks, task, prediction, packet, review


def test_dedup_top5_and_macro_micro(fixture):
    chunks, task, pred, packet, review = fixture
    metrics = score_packet(packet, chunks, review)["metrics"]
    assert metrics["hit_at_5"] == 1
    assert metrics["recall_at_5"] == 0.5
    assert metrics["cumulative_evidence_recall"] == 1
    assert metrics["citation_evidence_recall"] == 1
    assert metrics["faithfulness"] == metrics["task_success"] == 1
    assert retrieval_metrics({("d", "p2")}, ["a"] * 5 + ["b"], [], chunks)["hit_at_5"] == 0
    report, _ = evaluate([task], [pred], chunks)
    assert report["arms"]["agent"]["metrics"]["task_success"]["n"] == 0
    assert not report["arms"]["agent"]["complete_answer_review"]


def test_no_answer_and_empty_claims_not_perfect(fixture):
    chunks, task, pred, packet, review = fixture
    review["claims"] = []
    metrics = score_packet(packet, chunks, review)["metrics"]
    assert metrics["faithfulness"] is None
    assert metrics["task_success"] == 0
    task["unanswerable"] = True
    task["gold_evidence"] = []
    pred["result"].update(answer="INSUFFICIENT_EVIDENCE: Not available.", status="insufficient_evidence", citations=[])
    packet = review_packet(task, pred, chunks)
    review.update(packet_sha256=packet["packet_sha256"], refusal_correct=True, supported_citations=[], gold_evidence_support=[])
    metrics = score_packet(packet, chunks, review)["metrics"]
    assert metrics["recall_at_5"] is None
    assert metrics["refusal_accuracy"] == metrics["task_success"] == 1
    assert metrics["faithfulness"] is None


def test_unsupported_and_uncertain_claims(fixture):
    chunks, _, _, packet, review = fixture
    review["claims"][1].update(verdict="unsupported", support=[])
    metrics = score_packet(packet, chunks, review)["metrics"]
    assert metrics["faithfulness"] == metrics["unsupported_claim_rate"] == 0.5
    assert metrics["task_success"] == 0
    review["claims"][1]["verdict"] = "uncertain"
    metrics = score_packet(packet, chunks, review)["metrics"]
    assert metrics["unsupported_claim_rate"] == 0
    assert metrics["uncertain_claim_rate"] == 0.5
    assert metrics["task_success"] == 0


def test_stale_review_and_forged_citation(fixture):
    chunks, task, pred, packet, review = fixture
    review["packet_sha256"] = "old"
    with pytest.raises(ValueError, match="stale"):
        validate_review(packet, review)
    pred["result"]["citations"][0]["text"] = "forged text"
    with pytest.raises(ValueError, match="differs"):
        review_packet(task, pred, chunks)


def test_read_required_and_prior_turn_export(fixture):
    chunks, task, pred, _, _ = fixture
    pred["result"]["trace"] = pred["result"]["trace"][:2]
    packet = review_packet(task, pred, chunks)
    assert packet["valid_citation_ids"] == []
    pred["prior_read_ids"] = ["a"]
    packet = review_packet(task, pred, chunks)
    assert packet["valid_citation_ids"] == ["a"]
    assert packet["invalid_citation_ids"] == ["b"]


def test_missing_duplicate_and_unknown_predictions(fixture):
    chunks, task, pred, _, _ = fixture
    other = dict(task, task_id="other")
    report, _ = evaluate([task, other], [pred], chunks)
    assert report["arms"]["agent"]["missing_task_ids"] == ["other"]
    assert not report["arms"]["agent"]["complete_predictions"]
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate([task], [pred, pred], chunks)
    with pytest.raises(ValueError, match="eligible"):
        evaluate([dict(task, score_eligible=False)], [pred], chunks)
    with pytest.raises(ValueError, match="Unknown"):
        retrieval_metrics({("d", "p1")}, ["missing"], [], chunks)


def test_evidence_quote_must_be_original_and_read(fixture):
    _, _, _, packet, review = fixture
    review["claims"][0]["support"][0]["quote"] = "invented"
    with pytest.raises(ValueError, match="actually read"):
        validate_review(packet, review)


def test_location_coverage_is_not_semantic_coverage(fixture):
    chunks, _, _, packet, review = fixture
    review["gold_evidence_support"] = []
    metrics = score_packet(packet, chunks, review)["metrics"]
    assert metrics["citation_location_recall"] == 1
    assert metrics["citation_evidence_recall"] == 0


def test_completed_run_without_search_is_zero_recall(fixture):
    chunks, task, pred, _, _ = fixture
    pred["result"] = {"answer": "", "status": "stopped", "trace": []}
    packet = review_packet(task, pred, chunks)
    assert score_packet(packet, chunks)["metrics"]["recall_at_5"] == 0


def test_judge_validates_json_and_records_identity(fixture):
    import json

    _, _, _, packet, review = fixture
    payload = copy.deepcopy(review)
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kw: SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))], usage=None
                )
            )
        )
    )
    result = judge_packet(packet, client, "test-model")
    assert result["reviewer_type"] == "llm"
    assert result["human_reviewed"] is False
    assert result["usage"] is None


def test_gold_coverage_cannot_borrow_other_paragraph(fixture):
    _, _, _, packet, review = fixture
    review["gold_evidence_support"][0]["paragraph_id"] = "p2"
    with pytest.raises(ValueError, match="bind answer"):
        validate_review(packet, review)


def test_macro_differs_from_micro_and_ineligible_excluded(fixture):
    chunks, task, pred, _, _ = fixture
    second = copy.deepcopy(task)
    second.update(task_id="second", gold_evidence=[task["gold_evidence"][0]])
    other_pred = copy.deepcopy(pred)
    other_pred["task_id"] = "second"
    report, _ = evaluate([task, second, dict(task, task_id="excluded", score_eligible=False)], [pred, other_pred], chunks)
    summary = report["arms"]["agent"]
    assert summary["metrics"]["recall_at_5"]["mean"] == 0.75
    assert summary["micro_recall_at_5"] == 2 / 3
    assert report["excluded_task_ids"] == ["excluded"]
    assert summary["expected_tasks"] == 2


def test_score_cli_writes_packets_summary_and_template(fixture, tmp_path, monkeypatch):
    import corecoder.rag.evaluation as module

    chunks, task, pred, _, _ = fixture
    tasks, predictions, output = [tmp_path / name for name in ["tasks.jsonl", "predictions.jsonl", "score.json"]]
    module.write_jsonl(tasks, [task])
    module.write_jsonl(predictions, [pred])
    monkeypatch.setattr(module, "load_documents", lambda path: [])
    monkeypatch.setattr(module, "chunk_documents", lambda docs, size: [SimpleNamespace(**c) for c in chunks.values()])
    monkeypatch.setattr(module, "asdict", vars)
    module.main(["score", "--tasks", str(tasks), "--predictions", str(predictions), "--output", str(output)])
    assert output.exists()
    assert output.with_suffix(".md").exists()
    packet = module.load_jsonl(output.with_suffix(".packets.jsonl"))[0]
    template = module.load_jsonl(output.with_suffix(".review_template.jsonl"))[0]
    assert packet["packet_sha256"] == template["packet_sha256"]
    assert template["points"] == [None]


@pytest.mark.parametrize("invalid_json", [False, True])
def test_judge_failure_retains_usage_and_safe_reason(fixture, invalid_json):
    import json

    from corecoder.rag.evaluation import JudgeResponseError

    _, _, _, packet, review = fixture
    review["claims"][0]["support"][0]["quote"] = "secret-text-not-in-source"
    content = "secret-provider-content that is not JSON" if invalid_json else json.dumps(review)
    usage = {"prompt_tokens": 17, "completion_tokens": 8}
    response = SimpleNamespace(
        id="response-123",
        usage=SimpleNamespace(model_dump=lambda: usage),
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
    )
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: response)))
    with pytest.raises(JudgeResponseError) as caught:
        judge_packet(packet, client, "test")
    details = caught.value.diagnostics
    assert details["usage"] == usage and details["response_id"] == "response-123"
    assert len(details["response_sha256"]) == 64
    assert details["stage"] == ("response_json" if invalid_json else "review_validation")
    assert "secret-" not in json.dumps(details)
    assert details["reason"] == (
        "Judge response is not valid JSON" if invalid_json else "Support must quote an actually read original chunk"
    )


def test_report_write_failure_keeps_previous_artifact(tmp_path, monkeypatch):
    from corecoder.rag import evaluation

    path = tmp_path / "attempts.jsonl"
    path.write_text("previous successful record\n")

    def fail(*args):
        raise OSError("simulated interrupted replacement")

    monkeypatch.setattr(evaluation.os, "replace", fail)
    with pytest.raises(OSError):
        evaluation.write_jsonl(path, [{"status": "ok"}])
    assert path.read_text() == "previous successful record\n"
    assert list(tmp_path.iterdir()) == [path]


def test_judge_cli_persists_failed_response_diagnostics(fixture, tmp_path, monkeypatch):
    import json

    import corecoder.rag.evaluation as module

    chunks, task, prediction, _, review = fixture
    review["claims"][0]["support"][0]["quote"] = "private-wrong-excerpt"
    response = SimpleNamespace(
        id="response-456",
        usage=SimpleNamespace(model_dump=lambda: {"total_tokens": 25}),
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(review)))],
    )
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: response)), close=lambda: None)
    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: client)
    monkeypatch.setenv("EVIDENCEDESK_API_KEY", "test-private-key")
    monkeypatch.setenv("EVIDENCEDESK_MODEL", "test-model")
    monkeypatch.setattr(module, "load_documents", lambda path: [])
    monkeypatch.setattr(module, "chunk_documents", lambda docs, size: [SimpleNamespace(**c) for c in chunks.values()])
    monkeypatch.setattr(module, "asdict", vars)
    tasks, predictions, output = [tmp_path / p for p in ["tasks.jsonl", "predictions.jsonl", "reviews.jsonl"]]
    module.write_jsonl(tasks, [task])
    module.write_jsonl(predictions, [prediction])
    with pytest.raises(RuntimeError, match="Judge failed"):
        module.main(["judge", "--tasks", str(tasks), "--predictions", str(predictions), "--output", str(output)])
    attempts = module.load_jsonl(output.with_suffix(".attempts.jsonl"))
    assert len(attempts) == 1 and attempts[0]["status"] == "failed"
    assert attempts[0]["usage"] == {"total_tokens": 25}
    assert attempts[0]["stage"] == "review_validation"
    assert attempts[0]["reason"] == "Support must quote an actually read original chunk"
    assert "private-" not in json.dumps(attempts)
    assert not output.exists()
    # An explicit retry must append history rather than erase the first failure.
    with pytest.raises(RuntimeError, match="Judge failed"):
        module.main(["judge", "--tasks", str(tasks), "--predictions", str(predictions), "--output", str(output)])
    assert len(module.load_jsonl(output.with_suffix(".attempts.jsonl"))) == 2
