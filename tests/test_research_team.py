"""Offline orchestration checks; these do not measure model research quality."""

import json

import pytest

from corecoder.llm import LLMResponse, ToolCall
from corecoder.rag.team import TeamResearchRunner
from tests.test_research import FakeKB, ScriptedLLM, answer, call, chunk


def test_scoped_caption_document_chunks_cannot_cross_paper_boundaries():
    from corecoder.rag.team import _ScopedKnowledgeBase

    kb = FakeKB([chunk("c1", "p1"), chunk("c2", "p2")])
    requested = []

    def original_chunks(doc_id):
        requested.append(doc_id)
        return list(kb.chunks.values())

    kb.document_chunks = original_chunks
    scoped = _ScopedKnowledgeBase(kb, ["p1"])
    assert scoped.document_chunks("p2") == [] and requested == []
    assert [c["chunk_id"] for c in scoped.document_chunks("p1")] == ["c1"]


class RoleLLM:
    def __init__(self, direct_answer=False):
        self.calls = []
        self.step = [0]
        self.direct_answer = direct_answer

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        system = kwargs["messages"][0]["content"]
        ids = ["c1"] if '"current_doc_id": "p1"' in system else ["c2"] if '"current_doc_id": "p2"' in system else ["c1", "c2"]
        if not kwargs.get("tools"):
            payload = json.loads(kwargs["messages"][-1]["content"])
            ids = [entry["chunk_id"] for entry in payload["actually_read_evidence"]]
        first = self.step[0] == 0
        self.step[0] += 1
        if first and not self.direct_answer:
            return LLMResponse(
                tool_calls=[ToolCall("read-" + cid, "read_section", {"chunk_id": cid}) for cid in ids],
                prompt_tokens=100,
                completion_tokens=20,
            )
        return answer("; ".join("Evidence from " + cid + " [[" + cid + "]]" for cid in ids))


def corpus():
    return FakeKB([chunk(), chunk("c2", "p2", "Other results differ.")])


def test_four_roles_read_sources_independently_and_aggregate_usage():
    models = []

    def factory():
        model = RoleLLM()
        models.append(model)
        return model

    result = TeamResearchRunner(corpus(), factory).run("Compare these methods", ["p1", "p2"])
    assert result["status"] == "ok"
    assert len(models) == 4
    assert list(result["roles"]) == ["researcher_1", "researcher_2", "synthesizer", "verifier"]
    assert result["usage"]["model_calls"] == 8
    assert result["usage"]["tool_calls"] == 6
    assert {c["doc_id"] for c in result["citations"]} == {"p1", "p2"}
    for role in result["roles"].values():
        assert any(event.get("tool") == "read_section" for event in role["trace"])
    for model in models[2:]:
        assert "UNTRUSTED BACKGROUND" in model.calls[0]["messages"][-1]["content"]
        assert "Previously read valid evidence IDs:\n[]" in model.calls[0]["messages"][0]["content"]
    assert result["usage"]["estimated_cost"] is None


def test_subreports_are_not_automatically_citable():
    count = [0]

    def factory():
        count[0] += 1
        return RoleLLM(direct_answer=count[0] == 3)

    result = TeamResearchRunner(corpus(), factory).run("Compare methods", ["p1", "p2"])
    assert result["status"] == "incomplete"
    assert result["stop_reason"] == "synthesizer:invalid_citations"
    assert "verifier" not in result["roles"]
    assert result["answer"] == ""


def test_failed_worker_preserves_sibling_report_and_skips_downstream():
    count = [0]

    def factory():
        count[0] += 1
        if count[0] == 1:
            return ScriptedLLM([RuntimeError("sk-secret-must-not-leak")])
        return RoleLLM()

    result = TeamResearchRunner(corpus(), factory).run("Compare methods", ["p1", "p2"])
    assert result["status"] == "incomplete"
    assert len(result["roles"]) == 2
    assert sorted(role["status"] for role in result["roles"].values()) == ["error", "ok"]
    assert "sk-secret" not in json.dumps(result)


def test_calls_and_token_allocations_sum_to_global_limits():
    result = TeamResearchRunner(corpus(), RoleLLM, max_calls=7, max_total_tokens=80003).run("Compare", ["p1", "p2"])
    allocations = result["limits"]["allocations"]
    assert sum(role["max_calls"] for role in allocations.values()) == 7
    assert sum(role["max_total_tokens"] for role in allocations.values()) == 80003
    assert result["usage"]["model_calls"] <= 7
    assert result["status"] == "incomplete"
    assert "verifier" in result["roles"]
    assert result["roles"]["verifier"]["status"] == "stopped"


def test_global_tool_budget_is_divided_without_redistributing_worker_surplus():
    result = TeamResearchRunner(corpus(), RoleLLM, max_tool_calls=5).run("Compare", ["p1", "p2"])
    assert sum(a["max_tool_calls"] for a in result["limits"]["allocations"].values()) == 5
    assert result["usage"]["tool_calls"] <= 5
    assert result["status"] == "incomplete"
    with pytest.raises(ValueError, match="max_tool_calls"):
        TeamResearchRunner(corpus(), RoleLLM, max_tool_calls=3)


@pytest.mark.parametrize("ids", [["p1"], ["p1", "p1"], ["p1", "missing"], ["p1", "p2", "p3"], "p1,p2"])
def test_invalid_document_selection_fails_before_model_creation(ids):
    def forbidden():
        raise AssertionError("factory must not be called")

    with pytest.raises(ValueError):
        TeamResearchRunner(corpus(), forbidden).run("question", ids)


def test_shared_factory_model_is_rejected():
    model = RoleLLM()
    result = TeamResearchRunner(corpus(), lambda: model).run("Compare", ["p1", "p2"])
    assert result["status"] == "incomplete"
    assert any(role["stop_reason"] == "ValueError" for role in result["roles"].values())


def test_deadline_prevents_starting_later_stages(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr("corecoder.rag.team.time.monotonic", lambda: clock[0])
    count = [0]

    def factory():
        count[0] += 1
        clock[0] = 100.0
        return RoleLLM()

    result = TeamResearchRunner(corpus(), factory, max_seconds=1).run("Compare", ["p1", "p2"])
    assert result["status"] == "incomplete"
    assert len(result["roles"]) == 2
    assert all(role["status"] == "stopped" for role in result["roles"].values())
    assert count[0] == 1


def test_empty_question_and_invalid_budget_are_rejected():
    with pytest.raises(ValueError):
        TeamResearchRunner(corpus(), RoleLLM, max_calls=3)
    with pytest.raises(ValueError):
        TeamResearchRunner(corpus(), RoleLLM).run("", ["p1", "p2"])


@pytest.mark.parametrize("outside_role", [3, 4])
def test_synthesizer_and_verifier_cannot_read_a_third_document(outside_role):
    kb = FakeKB([chunk("c3", "p3", "Unrelated third paper"), chunk(), chunk("c2", "p2")])
    count = [0]

    def factory():
        count[0] += 1
        if count[0] == outside_role:
            return ScriptedLLM(
                [
                    call("search_documents", {"query": "third paper", "doc_id": "p3"}, "outside-search"),
                    call("read_section", {"chunk_id": "c3"}, "outside-read"),
                    answer("An unrelated finding [[c3]]"),
                ]
            )
        return RoleLLM()

    result = TeamResearchRunner(kb, factory).run("Compare selected papers", ["p1", "p2"])
    role = "synthesizer" if outside_role == 3 else "verifier"
    assert result["status"] == "incomplete"
    assert result["stop_reason"] == role + ":invalid_citations"
    assert result["roles"][role]["invalid_citations"] == ["c3"]
    assert not any(query[2] in (None, "p3") for query in kb.searches)
    assert result["answer"] == ""


def test_team_search_filters_before_ranking_and_preserves_empty_results():
    from corecoder.rag.team import _ScopedKnowledgeBase

    kb = FakeKB([chunk("c3", "p3"), chunk(), chunk("c2", "p2")])
    scoped = _ScopedKnowledgeBase(kb, ["p1", "p2"])
    assert [hit["doc_id"] for hit in scoped.search("result", top_k=2)] == ["p1", "p2"]
    assert scoped.search("result", doc_id="p3") == []
    assert scoped.search("missing") == []
    assert scoped.read("c3") is None
    assert scoped.neighbors("c3") == []
    assert {doc["doc_id"] for doc in scoped.list_documents()} == {"p1", "p2"}


def test_worker_task_explicitly_excludes_global_comparison_requirement():
    models = []

    def factory():
        model = RoleLLM()
        models.append(model)
        return model

    result = TeamResearchRunner(corpus(), factory).run("Compare both papers", ["p1", "p2"])
    assert result["status"] == "ok"
    for model in models[:2]:
        question = model.calls[0]["messages"][-1]["content"]
        assert "Your assigned task is ONLY" in question
        assert "other paper is intentionally excluded" in question
        assert "only if the original evidence cannot support your own assigned paper" in question
