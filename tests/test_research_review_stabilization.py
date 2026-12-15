"""Isolated candidate regressions; scripted responses are not live quality scores."""

import json

import pytest

from corecoder.llm import LLM
from corecoder.rag.research import ResearchRunner
from tests.test_research import FakeKB, ScriptedLLM, answer, call, chunk


def packet(text="Supported [[c1]]", *, missing=False, matrix=None):
    return {
        "coverage": [
            {
                "requirement": "requested fact",
                "status": "missing" if missing else "supported",
                "chunk_ids": [] if missing else ["c1"],
            }
        ],
        "evidence_matrix": matrix
        if matrix is not None
        else [{"doc_id": "p1", "dimension": "fact", "chunk_ids": [] if missing else ["c1"]}],
        "answer": text,
    }


def test_complete_fenced_json_is_accepted():
    model = ScriptedLLM(
        [call("read_section", {"chunk_id": "c1"}), answer("Draft [[c1]]"), answer("```json\n" + json.dumps(packet()) + "\n```")]
    )
    result = ResearchRunner(FakeKB(), model, answer_review=True, max_calls=3).run("What fact?")
    assert result["answer"] == "Supported [[c1]]"
    assert any(e["event"] == "answer_review_end" for e in result["trace"])


def test_refusal_explanation_is_checked_but_marker_preserved():
    revised = "INSUFFICIENT_EVIDENCE: The inspected passage has no requested carbon figure."
    model = ScriptedLLM(
        [
            call("read_section", {"chunk_id": "c1"}),
            answer("INSUFFICIENT_EVIDENCE: No carbon figure."),
            answer(json.dumps(packet(revised, missing=True))),
        ]
    )
    result = ResearchRunner(FakeKB(), model, answer_review=True, max_calls=3).run("What carbon figure?")
    assert result["status"] == "insufficient_evidence" and result["answer"] == revised
    assert any(e["event"] == "answer_review_end" for e in result["trace"])


def test_refusal_cannot_be_rewritten_as_unrelated_supported_number():
    draft = "INSUFFICIENT_EVIDENCE: No carbon figure in the inspected passage."
    model = ScriptedLLM(
        [call("read_section", {"chunk_id": "c1"}), answer(draft), answer(json.dumps(packet("83 percent [[c1]]")))]
    )
    result = ResearchRunner(FakeKB(), model, answer_review=True, max_calls=3).run("What carbon figure?")
    assert result["status"] == "insufficient_evidence" and result["answer"] == draft
    event = next(e for e in result["trace"] if e["event"] == "answer_review_skipped")
    assert event["validation_reason"] == "refusal_not_preserved"


def test_native_json_only_applies_to_review_and_does_not_mutate_model():
    seen = []
    responses = iter([call("read_section", {"chunk_id": "c1"}), answer("Draft [[c1]]"), answer(json.dumps(packet()))])

    class InspectLLM(LLM):
        def chat(self, **kwargs):
            seen.append(dict(self.extra))
            return next(responses)

    model = InspectLLM("qwen", "test-key", max_tokens=1024)
    original = dict(model.extra)
    result = ResearchRunner(FakeKB(), model, answer_review=True, max_calls=3).run("What fact?")
    assert result["status"] == "ok"
    assert all("response_format" not in item for item in seen[:-1])
    assert seen[-1]["response_format"] == {"type": "json_object"}
    assert model.extra == original


@pytest.mark.parametrize("complete", [False, True])
def test_comparison_matrix_covers_every_requested_paper(complete):
    kb = FakeKB([chunk("c1", "p1"), chunk("c2", "p2")])
    rows = [{"doc_id": "p1", "dimension": "method", "chunk_ids": ["c1"]}]
    if complete:
        rows.append({"doc_id": "p2", "dimension": "method", "chunk_ids": ["c2"]})
    model = ScriptedLLM([answer(json.dumps(packet("Revised comparison [[c1]] [[c2]]", matrix=rows)))])
    runner = ResearchRunner(kb, model, answer_review=True)
    runner._begin_operation()
    runner._register([kb.read("c1"), kb.read("c2")])
    runner.query_plan = {"intent": "comparison", "doc_ids": ["p1", "p2"]}
    runner._turn_doc_ids = ["p1", "p2"]
    draft = "Original comparison [[c1]] [[c2]]"
    revised = runner._review_answer("Compare both papers", draft)
    assert revised == ("Revised comparison [[c1]] [[c2]]" if complete else draft)
    if not complete:
        assert runner.trace[-1]["validation_reason"] == "incomplete_comparison_matrix"


@pytest.mark.parametrize(
    "body,reason",
    [
        ("```json\n{}", "incomplete_json_fence"),
        ("{invalid json", None),
    ],
)
def test_format_failure_diagnostics_never_include_response_body(body, reason):
    runner = ResearchRunner(FakeKB(), ScriptedLLM([answer(body)]), answer_review=True)
    runner._begin_operation()
    runner._register([runner.kb.read("c1")])
    assert runner._review_answer("What fact?", "Original [[c1]]") == "Original [[c1]]"
    event = runner.trace[-1]
    assert event["event"] == "answer_review_skipped" and body not in json.dumps(event)
    if reason:
        assert event["validation_reason"] == reason
    else:
        assert event["json_error_line"] == 1 and isinstance(event["json_error_column"], int)


def test_review_can_correct_single_bracket_references_to_actual_reads():
    model = ScriptedLLM(
        [call("read_section", {"chunk_id": "c1"}), answer("Fact [c1]"), answer(json.dumps(packet("Fact [[c1]]")))]
    )
    result = ResearchRunner(FakeKB(), model, answer_review=True, max_calls=3).run("What fact?")
    assert result["status"] == "ok" and result["answer"] == "Fact [[c1]]"
    assert any(e["event"] == "answer_review_end" for e in result["trace"])


def test_review_of_invalid_draft_cannot_legalize_an_unread_source():
    kb = FakeKB([chunk("c1", "p1"), chunk("c2", "p1")])
    invalid = packet("Fact [[c2]]")
    invalid["coverage"][0]["chunk_ids"] = ["c2"]
    invalid["evidence_matrix"][0]["chunk_ids"] = ["c2"]
    model = ScriptedLLM([call("read_section", {"chunk_id": "c1"}), answer("Fact [[c2]]"), answer(json.dumps(invalid))])
    runner = ResearchRunner(kb, model, answer_review=True, max_calls=3)
    result = runner.run("What fact?")
    assert result["status"] == "invalid_citations" and result["answer"] == "Fact [[c2]]"
    assert set(runner.evidence) == {"c1"}
    event = next(e for e in result["trace"] if e["event"] == "answer_review_skipped")
    assert event["validation_reason"] == "unread_source"


def test_team_worker_state_has_only_its_actual_assignment():
    from corecoder.rag.team import TeamResearchRunner
    from tests.test_research_team import RoleLLM, corpus

    models = []

    def factory():
        model = RoleLLM()
        models.append(model)
        return model

    result = TeamResearchRunner(corpus(), factory).run("Compare both papers", ["p1", "p2"])
    assert result["status"] == "ok" and len(models) == 4
    for index, model in enumerate(models):
        system = model.calls[0]["messages"][0]["content"]
        state = json.loads(system.split("Conversation state:\n", 1)[1].split("\nRecalled notes", 1)[0])
        if index < 2:
            assert state["current_doc_id"] in {"p1", "p2"}
            assert state["comparison_doc_ids"] == []
        else:
            assert state["current_doc_id"] is None
            assert state["comparison_doc_ids"] == ["p1", "p2"]


def test_nonfactual_compliance_is_separate_from_factual_coverage():
    payload = packet()
    payload["constraints"] = [{"requirement": "Do not rank across benchmarks", "met": True}]
    model = ScriptedLLM([answer(json.dumps(payload))])
    runner = ResearchRunner(FakeKB(), model, answer_review=True)
    runner._begin_operation()
    runner._register([runner.kb.read("c1")])
    assert runner._review_answer("Describe the method; do not rank benchmarks", "Draft [[c1]]") == "Supported [[c1]]"
    assert runner.trace[-1]["constraints"] == payload["constraints"]
    assert '"constraints"' in model.calls[0]["messages"][0]["content"]


def test_factual_requirement_without_source_still_rejected():
    payload = packet()
    payload["coverage"][0]["chunk_ids"] = []
    payload["constraints"] = [{"requirement": "Use English", "met": True}]
    runner = ResearchRunner(FakeKB(), ScriptedLLM([answer(json.dumps(payload))]), answer_review=True)
    runner._begin_operation()
    runner._register([runner.kb.read("c1")])
    assert runner._review_answer("What factual finding?", "Draft [[c1]]") == "Draft [[c1]]"
    assert runner.trace[-1]["validation_reason"] == "invalid_coverage"


def test_constraint_compliance_schema_is_validated():
    payload = packet()
    payload["constraints"] = [{"requirement": "Use English", "met": "yes"}]
    runner = ResearchRunner(FakeKB(), ScriptedLLM([answer(json.dumps(payload))]), answer_review=True)
    runner._begin_operation()
    runner._register([runner.kb.read("c1")])
    assert runner._review_answer("Describe the method in English", "Draft [[c1]]") == "Draft [[c1]]"
    assert runner.trace[-1]["validation_reason"] == "invalid_constraints"
