"""Regression cases for observed v1 follow-up failures; staged before the v2 fix."""

import json

import pytest

from corecoder.rag.research import ResearchRunner
from tests.test_research import ScriptedLLM, answer, call
from tests.test_research_nlu_memory import Papers, plan


def test_missing_citation_repair_uses_actually_read_evidence_within_budget():
    model = ScriptedLLM(
        [call("read_section", {"chunk_id": "c1"}), answer("Supported fact without an ID."), answer("Supported fact [[c1]]")]
    )
    runner = ResearchRunner(Papers(), model, citation_repair=True, max_calls=3)
    result = runner.run("What does EMCAD say?")
    assert result["status"] == "ok"
    assert result["usage"]["model_calls"] == 3
    payload = json.loads(model.calls[-1]["messages"][-1]["content"])
    assert [e["chunk_id"] for e in payload["actually_read_evidence"]] == ["c1"]
    assert len([m for m in runner.agent.messages if m["role"] == "user"]) == 1


def test_missing_citation_repair_does_not_use_prior_other_paper_ledger():
    model = ScriptedLLM(
        [
            plan(),
            call("read_section", {"chunk_id": "c1"}),
            answer("Supported fact without an ID."),
            answer("Supported fact [[c1]]"),
        ]
    )
    runner = ResearchRunner(Papers(), model, query_rewrite=True, citation_repair=True, max_calls=4)
    runner._register([runner.kb.read("c2")])
    result = runner.run("What does EMCAD say?")
    assert result["status"] == "ok"
    payload = json.loads(model.calls[-1]["messages"][-1]["content"])
    assert {e["doc_id"] for e in payload["actually_read_evidence"]} == {"p1"}


def test_query_interpretation_uses_original_user_log_after_compaction():
    model = ScriptedLLM([plan(), answer("INSUFFICIENT_EVIDENCE: fixture")])
    runner = ResearchRunner(Papers(), model, mode="fixed", doc_id="p1", query_rewrite=True)
    runner.user_questions = ["Focus on EMCAD encoders.", "What pretraining does the same paper use?"]
    runner.agent.messages = [
        {"role": "user", "content": "[Context compressed - conversation summary]\nPOISONED_ASSISTANT_FACT about LiVOS."},
        {"role": "assistant", "content": "Summary acknowledged."},
    ]
    runner.run("Combine the previous discussion topics for EMCAD.")
    payload = json.loads(model.calls[0]["messages"][-1]["content"])
    assert [x["content"] for x in payload["recent_user_questions"]] == [
        "Focus on EMCAD encoders.",
        "What pretraining does the same paper use?",
    ]
    assert "POISONED_ASSISTANT_FACT" not in json.dumps(payload)


def test_legacy_compaction_summary_cannot_supply_a_paper_reference():
    model = ScriptedLLM([])
    runner = ResearchRunner(Papers(), model, query_rewrite=True)
    runner.agent.messages = [
        {"role": "user", "content": "[Context compressed - conversation summary]\nThe assistant guessed EMCAD facts."},
        {"role": "assistant", "content": "Summary acknowledged."},
    ]
    result = runner.run("What datasets does it use?")
    assert result["status"] == "needs_clarification"
    assert not model.calls


def test_original_user_history_roundtrips_and_malformed_history_is_rejected(tmp_path):
    runner = ResearchRunner(Papers(), ScriptedLLM([call("read_section", {"chunk_id": "c1"}), answer("Fact [[c1]]")]))
    runner.run("Original EMCAD user question")
    path = tmp_path / "session.json"
    runner.save(path)
    data = json.loads(path.read_text())
    assert data["user_questions"] == ["Original EMCAD user question"]
    restored = ResearchRunner.load(path, Papers(), ScriptedLLM([]))
    assert restored.user_questions == data["user_questions"]
    data["user_questions"] = [{"assistant_fact": "not a user question"}]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="user question history"):
        ResearchRunner.load(path, Papers(), ScriptedLLM([]))


def test_user_question_buffer_is_bounded_and_does_not_copy_assistant_facts():
    runner = ResearchRunner(Papers(), ScriptedLLM([answer("INSUFFICIENT_EVIDENCE: ASSISTANT_ONLY_VALUE") for _ in range(8)]))
    questions = [f"Original user topic {i}" for i in range(8)]
    for q in questions:
        runner.run(q)
    assert runner.user_questions == questions[-6:]
    assert "ASSISTANT_ONLY_VALUE" not in json.dumps(runner.user_questions)


def test_last_model_request_closes_from_read_evidence_instead_of_starting_more_tools():
    class KeepsReading:
        def __init__(self):
            self.calls = []

        def chat(self, **kwargs):
            self.calls.append(kwargs)
            if kwargs.get("tools"):
                return call("read_section", {"chunk_id": "c1"}, str(len(self.calls)))
            return answer("Supported source fact [[c1]]")

    model = KeepsReading()
    result = ResearchRunner(Papers(), model, max_calls=2).run("What does EMCAD say?")
    assert result["status"] == "ok" and result["usage"]["model_calls"] == 2
    assert model.calls[0]["tools"] and not model.calls[1]["tools"]


def test_fixed_pipeline_does_not_silently_drop_second_rewritten_topic():
    from corecoder.rag.nlu import parse_plan

    runner = ResearchRunner(Papers(), ScriptedLLM([]), mode="fixed", doc_id="p1")
    proposal = json.loads(plan().content)
    proposal["search_queries"] = ["EMCAD encoders", "EMCAD pretraining sources"]
    parsed = parse_plan(json.dumps(proposal), runner, "Summarize EMCAD encoders and pretraining", runner.kb.list_documents())
    assert parsed["search_queries"] == ["EMCAD encoders EMCAD pretraining sources"]


def test_reread_original_chunk_is_not_crowded_out_by_twenty_newer_ledger_entries():
    from tests.test_research import FakeKB, chunk

    kb = FakeKB([chunk("c1", "p1"), *[chunk(f"noise{i}", "p2") for i in range(25)]])
    model = ScriptedLLM(
        [call("read_section", {"chunk_id": "c1"}), answer("Supported fact without an ID."), answer("Supported fact [[c1]]")]
    )
    runner = ResearchRunner(kb, model, citation_repair=True, max_calls=3)
    runner._register([kb.read(cid) for cid in ["c1", *[f"noise{i}" for i in range(25)]]])
    result = runner.run("Read the current source detail.")
    assert result["status"] == "ok"
    payload = json.loads(model.calls[-1]["messages"][-1]["content"])
    assert payload["actually_read_evidence"][0]["chunk_id"] == "c1"
    assert len(payload["actually_read_evidence"]) == 20


def test_low_remaining_tokens_closes_before_another_tool_round():
    class KeepsReading:
        def __init__(self):
            self.calls = []

        def chat(self, **kwargs):
            from corecoder.llm import LLMResponse

            self.calls.append(kwargs)
            if kwargs.get("tools"):
                return LLMResponse(
                    tool_calls=call("read_section", {"chunk_id": "c1"}).tool_calls,
                    prompt_tokens=7000,
                    completion_tokens=100,
                )
            return answer("Supported source fact [[c1]]")

    model = KeepsReading()
    result = ResearchRunner(Papers(), model, max_calls=10, max_total_tokens=10000).run("What does EMCAD say?")
    assert result["status"] == "ok"
    assert len(model.calls) == 2 and not model.calls[-1]["tools"]
    assert result["usage"]["accounted_tokens"] <= 10000


def test_final_request_has_original_evidence_and_no_tool_protocol_history():
    class ProtocolSensitive:
        def __init__(self):
            self.calls = []

        def chat(self, **kwargs):
            self.calls.append(kwargs)
            if kwargs.get("tools"):
                return call("read_section", {"chunk_id": "c1"})
            if any(m.get("role") == "tool" or m.get("tool_calls") for m in kwargs["messages"]):
                return answer("<tool_call>read_section</tool_call>")
            payload = json.loads(kwargs["messages"][-1]["content"])
            assert payload["question"] == "What does EMCAD say?"
            assert payload["actually_read_evidence"][0]["chunk_id"] == "c1"
            return answer("Supported fact [[c1]]")

    model = ProtocolSensitive()
    result = ResearchRunner(Papers(), model, max_calls=2).run("What does EMCAD say?")
    assert result["status"] == "ok"
    assert any(m.get("role") == "tool" for m in model.calls[0]["messages"]) is False


@pytest.mark.parametrize(
    "draft,remaining,read_ids,fixed_scope",
    [
        ("Fact [[c1]]", [], ["c1"], None),
        ("Fact [[missing_chunk]]", ["missing_chunk"], [], None),
        ("Fact [[c1]] [[missing_chunk]]", ["missing_chunk"], ["c1"], None),
        ("Other paper [[c2]]", ["c2"], [], "p1"),
    ],
)
def test_citation_repair_reports_post_read_failures_and_preserves_initial_trace(draft, remaining, read_ids, fixed_scope):
    final = "Supported fact [[c1]]" if read_ids else "INSUFFICIENT_EVIDENCE: no read source"
    model = ScriptedLLM([answer(draft), answer(final)])
    runner = ResearchRunner(Papers(), model, doc_id=fixed_scope, citation_repair=True, max_calls=3)

    result = runner.run("What does the paper say?")

    payload = json.loads(model.calls[-1]["messages"][-1]["content"])
    assert payload["unread_or_invalid_ids"] == remaining
    assert [chunk["chunk_id"] for chunk in payload["actually_read_evidence"]] == read_ids
    assert not set(remaining) & set(read_ids)
    initial = next(event["invalid_ids"] for event in result["trace"] if event["event"] == "citation_repair_start")
    assert set(initial) == set(read_ids + remaining)
    assert result["status"] == ("ok" if read_ids else "insufficient_evidence")


def review_response(text="Method A achieved 83 percent accuracy. [[c1]]", *, ids=None, doc="p1"):
    return answer(
        json.dumps(
            {
                "coverage": [{"requirement": "accuracy", "status": "supported", "chunk_ids": ids or ["c1"]}],
                "evidence_matrix": [{"doc_id": doc, "dimension": "accuracy", "chunk_ids": ids or ["c1"]}],
                "answer": text,
            }
        )
    )


def test_answer_review_revises_only_from_reads_and_keeps_original_user_topics():
    from tests.test_research import FakeKB

    model = ScriptedLLM(
        [
            call("read_section", {"chunk_id": "c1"}),
            answer("83 percent and an unsupported extra result. [[c1]]"),
            review_response(),
        ]
    )
    runner = ResearchRunner(FakeKB(), model, answer_review=True, max_calls=3)
    runner.user_questions = ["Which encoder?", "Which pretraining?"]
    result = runner.run("Recap both topics and the accuracy.")
    assert result["status"] == "ok"
    assert "unsupported extra" not in result["answer"]
    packet = json.loads(model.calls[-1]["messages"][-1]["content"])
    assert packet["recent_user_questions"] == ["Which encoder?", "Which pretraining?"]
    assert [c["chunk_id"] for c in packet["actually_read_evidence"]] == ["c1"]
    event = next(e for e in result["trace"] if e["event"] == "answer_review_end")
    assert event["evidence_matrix"][0]["doc_id"] == "p1"
    assert runner.agent.messages[-1]["content"] == result["answer"]
    assert result["usage"]["model_calls"] == 3


@pytest.mark.parametrize(
    "response",
    [
        review_response(ids=["unread"]),
        review_response(doc="p2"),
        review_response(text="Unsupported [[unread]]"),
        answer('{"coverage": [], "evidence_matrix": [], "answer": ""}'),
        answer("not json"),
        call("read_section", {"chunk_id": "c1"}),
    ],
)
def test_answer_review_rejects_unread_wrong_paper_and_malformed_results(response):
    from tests.test_research import FakeKB

    draft = "Original fact [[c1]]"
    runner = ResearchRunner(
        FakeKB(),
        ScriptedLLM(
            [
                call("read_section", {"chunk_id": "c1"}),
                answer(draft),
                response,
            ]
        ),
        answer_review=True,
        max_calls=3,
    )
    result = runner.run("What accuracy?")
    assert result["status"] == "ok" and result["answer"] == draft
    assert any(e["event"] == "answer_review_skipped" for e in result["trace"])
    assert not any(e["event"] == "answer_review_end" for e in result["trace"])


def test_answer_review_does_not_discard_valid_draft_at_budget_limit():
    from tests.test_research import FakeKB

    model = ScriptedLLM([call("read_section", {"chunk_id": "c1"}), answer("Fact [[c1]]")])
    result = ResearchRunner(FakeKB(), model, answer_review=True, max_calls=2).run("What accuracy?")
    assert result["status"] == "ok" and result["answer"] == "Fact [[c1]]"
    assert len(model.calls) == 2
    assert any(e["event"] == "answer_review_skipped" for e in result["trace"])


def test_answer_review_is_opt_in_and_omits_clarifications():
    from tests.test_research import FakeKB

    for enabled in (False, True):
        model = ScriptedLLM([answer("CLARIFICATION_NEEDED: Which paper?")])
        result = ResearchRunner(FakeKB(), model, answer_review=enabled).run("Which one?")
        assert result["status"] == "needs_clarification" and len(model.calls) == 1
    with pytest.raises(ValueError, match="answer_review"):
        ResearchRunner(FakeKB(), ScriptedLLM([]), answer_review="yes")
