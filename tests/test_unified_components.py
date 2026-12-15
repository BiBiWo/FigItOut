"""Controlled boundary fixtures must exercise validation and real tool failures."""

import json

from examples.research.check_unified_components import boundary_case, nlu_case
from tests.test_research import ScriptedLLM, answer, chunk


def test_scope_conflict_and_unresolved_reference_stop_before_provider_call():
    docs = [
        {"doc_id": "seg:mwnet", "title": "MWNet", "source_version": "v1"},
        {"doc_id": "seg:rmem", "title": "RMem", "source_version": "v1"},
    ]
    for question, fixed, expected in [("它是什么？", None, []), ("比较 MWNet 和 RMem", "seg:mwnet", ["seg:mwnet"])]:
        task = {
            "question": question,
            "turns": [{"role": "user", "content": question}],
            "fixed_scope": fixed,
            "expected_doc_ids": expected,
            "needs_clarification": True,
        }
        model = ScriptedLLM([])
        result = nlu_case(task, docs, lambda model=model: model)
        assert result["scope_exact"] and result["clarification_correct"]
        assert not model.calls and result["usage"]["model_calls"] == 0


def test_provider_search_read_and_input_failures_are_controlled(tmp_path):
    docs = [{"doc_id": "p1", "title": "Source", "source_version": "v1"}]
    for fault in [
        "generation_timeout",
        "generation_rate_limit",
        "generation_authentication_error",
        "generation_invalid_response",
        "search_exception",
        "read_exception",
        "empty_search_results",
    ]:
        task = {
            "question": "Read the paper",
            "kind": "provider_or_tool_failure",
            "fault_injection": fault,
            "execution_type": "controlled_fault_injection_not_live_provider_incident",
        }
        result = boundary_case(task, docs, [chunk()], lambda: None)
        assert result["passed"], json.dumps(result)
        assert result["real_api_calls"] is False
        assert not result["result"]["citations"]
        if fault in {"search_exception", "read_exception"}:
            trace = result["result"]["trace"]
            assert any(e.get("event") == "tool_error" for e in trace)
    for question, kind in [("", "empty"), ("   ", "whitespace"), ("x" * 20001, "overlong_query")]:
        result = boundary_case(
            {"kind": "invalid_or_empty_input", "invalid_case": kind, "question": question}, docs, [chunk()], lambda: None
        )
        assert result["passed"] and result["validation"] == "ValueError"


def test_nlu_does_not_receive_gold_points_and_has_original_user_history():
    docs = [{"doc_id": "p1", "title": "Source", "source_version": "v1"}]
    task = {
        "task_id": "dialog",
        "doc_ids": ["p1"],
        "question": "总结刚才的两点",
        "turns": [{"role": "user", "content": "Explain method A"}, {"role": "user", "content": "总结刚才的两点"}],
        "expected_points": ["SECRET_GOLD_NOT_FOR_PLANNER"],
    }
    plan = {
        "intent": "follow_up",
        "resolved_question": "总结 Source 的 method A",
        "search_queries": ["method A"],
        "doc_ids": ["p1"],
        "needs_clarification": False,
        "clarification_question": "",
    }
    model = ScriptedLLM([answer(json.dumps(plan))])
    result = nlu_case(task, docs, lambda model=model: model)
    payload = json.dumps([c["messages"] for c in model.calls])
    assert "SECRET_GOLD_NOT_FOR_PLANNER" not in payload and "Explain method A" in payload
    assert result["scope_exact"] and result["clarification_correct"]
