"""Review coverage and provenance must not turn missing/empty answers into success."""

import copy

import pytest

from corecoder.rag.evaluation import JudgeResponseError, fingerprint, review_packet, validate_review, write_json
from examples.research import review_evaluation as review
from tests import test_rag_evaluation as evaluation_tests


@pytest.fixture
def evaluation_case():
    return evaluation_tests.fixture.__wrapped__()


def test_empty_answer_rule_marks_failure_without_model_or_vacuous_faithfulness(evaluation_case, tmp_path):
    chunks, task, prediction, _, _ = evaluation_case
    prediction = copy.deepcopy(prediction)
    prediction["arm"] = "fixed_rag"
    prediction["result"].update(answer="", citations=[], status="error")
    report = review.review_run([task], [prediction], chunks, tmp_path, object(), "not-called", split="dev", pause=0)
    metrics = report["arms"]["fixed_rag"]["metrics"]
    assert metrics["task_success"]["mean"] == 0 and metrics["faithfulness"]["mean"] is None
    assert report["judge_provider_attempts"] == 0 and report["reviewer_counts"] == {"rule": 1}
    packet = review_packet(task, prediction, chunks)
    rule = review.empty_answer_review(packet)
    rule["points"] = [True]
    with pytest.raises(ValueError, match="empty answer unsuccessful"):
        validate_review(packet, rule)
    rule["points"] = [False]
    packet["answer"] = "Some nonempty answer"
    with pytest.raises(ValueError, match="empty answer unsuccessful"):
        validate_review(packet, rule)


def test_matched_cross_paper_comparison_uses_equal_task_sets(evaluation_case):
    chunks, original, base, _, annotation = evaluation_case
    single = {**original, "task_id": "single", "doc_ids": ["d"]}
    cross = {**original, "task_id": "cross", "task_type": "cross_document", "doc_ids": ["d", "other"]}
    predictions, reviews = [], []
    for task in [single, cross]:
        for arm in review.ARMS:
            if arm == "multi_agent" and task is single:
                continue
            prediction = copy.deepcopy(base)
            prediction.update(task_id=task["task_id"], arm=arm)
            packet = review_packet(task, prediction, chunks)
            result = copy.deepcopy(annotation)
            result.update(task_id=task["task_id"], arm=arm, packet_sha256=packet["packet_sha256"])
            predictions.append(prediction)
            reviews.append(result)
    report, _ = review.build_report([single, cross], predictions, chunks, reviews, "dev")
    assert report["arms"]["fixed_rag"]["expected_tasks"] == 2
    assert report["arms"]["multi_agent"]["expected_tasks"] == 1
    assert all(a["expected_tasks"] == 1 for a in report["matched_two_paper_cross_document"].values())
    assert all(a["complete_answer_review"] for a in report["arms"].values())


def test_failed_judgments_are_bounded_and_never_count_as_reviewed(evaluation_case, tmp_path, monkeypatch):
    chunks, task, prediction, _, _ = evaluation_case
    prediction = {**prediction, "arm": "single_agent"}
    calls = []

    def fail(*args):
        calls.append(1)
        raise JudgeResponseError("Invalid exact quote", {"usage": {"total_tokens": 10}})

    monkeypatch.setattr(review, "judge_packet", fail)
    for _ in range(4):
        report = review.review_run([task], [prediction], chunks, tmp_path, object(), "fixture", split="dev", pause=0)
    assert len(calls) == 3 and report["judge_provider_attempts"] == 3
    assert not report["arms"]["single_agent"]["complete_answer_review"]
    assert report["arms"]["single_agent"]["metrics"]["task_success"]["mean"] is None


def test_saved_review_for_another_packet_is_rejected(evaluation_case, tmp_path):
    chunks, task, prediction, _, annotation = evaluation_case
    prediction = {**prediction, "arm": "single_agent"}
    saved = {**annotation, "packet_sha256": "old-answer"}
    path = tmp_path / (fingerprint([prediction["task_id"], prediction["arm"]])[:24] + ".json")
    write_json(path, saved)
    with pytest.raises(ValueError, match="stale"):
        review.review_run([task], [prediction], chunks, tmp_path, object(), "not-called", split="dev", pause=0)
