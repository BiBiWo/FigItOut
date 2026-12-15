"""Query planning and long-term memory boundaries; no live model calls."""

import json

import pytest

from corecoder.llm import LLMResponse
from corecoder.rag.memory import MemoryStore, current_source_versions
from corecoder.rag.nlu import document_mentions, parse_plan
from corecoder.rag.research import ResearchRunner
from tests.test_research import FakeKB, ScriptedLLM, answer, call, chunk


class Papers(FakeKB):
    def __init__(self):
        super().__init__([chunk("c1", "p1"), chunk("c2", "p2"), chunk("c3", "p3")])

    def list_documents(self):
        return [
            {"doc_id": id, "title": title, "source_version": "v1"}
            for id, title in [
                ("p1", "EMCAD: Efficient decoder"),
                ("p2", "LiVOS: Linear matching"),
                ("p3", "RMem: Restricted memory"),
            ]
        ]


def test_memory_recall_accepts_mixed_keywords_without_cross_owner_or_sql_wildcards(tmp_path):
    store = MemoryStore(tmp_path / "notes.sqlite")
    store.put("alice", "research/boundary", "阅读 MWNet 时关注边界细节。")
    store.put("alice", "research/other", "阅读其他分割论文。")
    store.put("bob", "private", "边界细节 boundary details MWNet")
    hits = store.search("alice", "边界细节 boundary details MWNet")
    assert [n["name"] for n in hits] == ["research/boundary"]
    assert store.search("alice", "%_'") == []


def test_citation_repair_keeps_preferences_and_original_user_turn(tmp_path):
    store = MemoryStore(tmp_path / "notes.sqlite")
    store.put("alice", "preference/format", "请用中文，以适用范围结尾。")
    llm = ScriptedLLM(
        [call("read_section", {"chunk_id": "c1"}), answer("初稿 [[c1]] [[fabricated]]"), answer("原文支持此结论 [[c1]]")]
    )
    runner = ResearchRunner(Papers(), llm, memory_store=store, memory_owner="alice", citation_repair=True)
    result = runner.run("Describe EMCAD.")
    assert result["status"] == "ok"
    payload = json.loads(llm.calls[-1]["messages"][-1]["content"])
    assert payload["recalled_notes"][0]["text"] == "请用中文，以适用范围结尾。"
    assert payload["question"] == "Describe EMCAD."
    assert [m["content"] for m in runner.agent.messages if m["role"] == "user"] == ["Describe EMCAD."]
    assert {c["chunk_id"] for c in result["citations"]} == {"c1"}


def plan(ids=("p1",), query="EMCAD benchmark datasets", intent="follow_up"):
    return LLMResponse(
        content=json.dumps(
            {
                "intent": intent,
                "resolved_question": "What datasets does EMCAD use?",
                "search_queries": [query],
                "doc_ids": list(ids),
                "needs_clarification": False,
                "clarification_question": "",
            }
        ),
        prompt_tokens=100,
        completion_tokens=40,
    )


def test_fixed_rewrite_uses_query_but_preserves_user_question_and_budget():
    kb = Papers()
    llm = ScriptedLLM([plan(), answer()])
    runner = ResearchRunner(kb, llm, mode="fixed", doc_id="p1", query_rewrite=True)
    result = runner.run("What datasets does it use?")
    assert result["status"] == "ok" and result["usage"]["model_calls"] == 2
    assert kb.searches[0][:3] == ("EMCAD benchmark datasets", 5, "p1")
    assert runner.agent.messages[0]["content"] == "What datasets does it use?"
    assert result["query_plan"]["doc_ids"] == ["p1"]
    runner = ResearchRunner(Papers(), ScriptedLLM([plan()]), mode="fixed", doc_id="p1", query_rewrite=True, max_calls=1)
    assert runner.run("What datasets does it use?")["stop_reason"] == "model_call_limit"


def test_ambiguous_pronoun_and_fixed_scope_conflict_clarify_without_api():
    llm = ScriptedLLM([])
    runner = ResearchRunner(Papers(), llm, query_rewrite=True)
    result = runner.run("它的实验指标是什么？")
    assert result["status"] == "needs_clarification" and not llm.calls
    assert result["usage"]["model_calls"] == 0 and not runner.kb.searches
    scoped = ResearchRunner(Papers(), llm, query_rewrite=True, doc_id="p1")
    assert scoped.run("Compare EMCAD and LiVOS")["status"] == "needs_clarification"
    assert not llm.calls


def test_unknown_planner_document_falls_back_without_leaking_model_content():
    bad = plan(ids=("fabricated-private-id",))
    main = ScriptedLLM([bad, answer()])
    result = ResearchRunner(Papers(), main, mode="fixed", query_rewrite=True).run("What does EMCAD propose?")
    assert result["status"] == "ok" and result["query_plan"]["doc_ids"] == ["p1"]
    assert "fabricated-private-id" not in json.dumps(result)
    assert any(e["event"] == "query_interpretation_fallback" for e in result["trace"])


def test_multi_paper_plan_scopes_search_and_forbids_past_out_of_scope_citations():
    kb = Papers()
    model = ScriptedLLM(
        [
            plan(("p1", "p2"), query="compare methods", intent="comparison"),
            call("search_documents", {"query": "compare methods"}),
            answer("Outside [[c3]]"),
        ]
    )
    runner = ResearchRunner(kb, model, query_rewrite=True)
    runner._register([kb.read("c3")])
    result = runner.run("Compare EMCAD and LiVOS")
    assert result["status"] == "invalid_citations" and result["invalid_citations"] == ["c3"]
    assert {s[2] for s in kb.searches} == {"p1", "p2"}


def test_nlu_context_uses_user_history_not_previous_assistant_facts():
    llm = ScriptedLLM([plan(), answer()])
    runner = ResearchRunner(Papers(), llm, mode="fixed", query_rewrite=True)
    runner.agent.messages = [
        {"role": "user", "content": "Focus on EMCAD."},
        {"role": "assistant", "content": "PRIOR_SPECULATIVE_FACT"},
    ]
    result = runner.run("What datasets does it use?")
    assert result["status"] == "ok"
    planner_input = llm.calls[0]["messages"][-1]["content"]
    assert "Focus on EMCAD." in planner_input and "PRIOR_SPECULATIVE_FACT" not in planner_input


def test_classification_covers_all_requested_papers_and_requires_no_unique_bucket():
    kb = Papers()
    model = ScriptedLLM(
        [plan(("p1", "p2"), query="methods taxonomy", intent="classification"), answer("A [[c1]], B [[c2]], C [[c3]]")]
    )
    result = ResearchRunner(kb, model, mode="fixed", query_rewrite=True).run("总结方法分类")
    assert result["status"] == "ok" and result["query_plan"]["doc_ids"] == ["p1", "p2", "p3"]
    assert {s[2] for s in kb.searches} == {"p1", "p2", "p3"}
    assert document_mentions("请比较EMCAD和LiVOS的效率", kb.list_documents()) == ["p1", "p2"]
    r = ResearchRunner(kb, ScriptedLLM([]), query_rewrite=True)
    assert r.run("这个方法怎么分类？")["status"] == "needs_clarification"


def test_query_plan_rejects_arbitrary_known_paper_for_unresolved_pronoun():
    r = ResearchRunner(Papers(), ScriptedLLM([]))
    with pytest.raises(ValueError, match="Unresolved"):
        parse_plan(plan(("p2",)).content, r, "What does it use?", r.kb.list_documents())


def test_recalled_research_notes_refresh_on_update_delete_and_owner_binding(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    store.put("alice", "research/note", "topic ORIGINAL_VALUE_NOT_A_KEYWORD")
    llm = ScriptedLLM([call("recall_memory", {"query": "topic"}), answer("INSUFFICIENT_EVIDENCE: notes need sources")])
    r = ResearchRunner(Papers(), llm, memory_store=store, memory_owner="alice")
    r.run("Recall earlier work")
    assert r.state["recalled_notes"][0]["text"] == "topic ORIGINAL_VALUE_NOT_A_KEYWORD"
    path = tmp_path / "session.json"
    r.save(path)
    store.put("alice", "research/note", "UPDATED_NOTE")
    restored = ResearchRunner.load(
        path, Papers(), ScriptedLLM([answer("INSUFFICIENT_EVIDENCE: unknown")]), memory_store=store, memory_owner="alice"
    )
    result = restored.run("Continue")
    assert result["state"]["recalled_notes"][0]["text"] == "UPDATED_NOTE"
    assert "ORIGINAL_VALUE_NOT_A_KEYWORD" not in json.dumps(restored.agent.messages)
    store.delete("alice", "research/note")
    restored.save(path)
    again = ResearchRunner.load(path, Papers(), ScriptedLLM([]), memory_store=store, memory_owner="alice")
    assert not again.state["recalled_notes"]
    with pytest.raises(ValueError, match="different memory owner"):
        ResearchRunner.load(path, Papers(), ScriptedLLM([]), memory_store=store, memory_owner="bob")


def test_memory_off_clears_background_and_does_not_register_recall_tool(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    store.put("alice", "preference/style", "PRIVATE_STYLE")
    llm = ScriptedLLM([answer("INSUFFICIENT_EVIDENCE: unknown")])
    r = ResearchRunner(Papers(), llm, memory_store=store, memory_owner="alice", memory_enabled=False)
    r.state["recalled_notes"] = [{"name": "preference/style", "text": "PRIVATE_STYLE", "sources": {}}]
    result = r.run("q")
    assert not result["state"]["recalled_notes"] and "recall_memory" not in r.tool_schemas
    assert "PRIVATE_STYLE" not in json.dumps([c["messages"] for c in llm.calls])


def test_pdf_image_changes_invalidate_notes_without_changing_native_version(tmp_path):
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"original image bytes")
    kb = Papers()
    docs = kb.list_documents()
    docs[0]["source"] = str(pdf)
    kb.list_documents = lambda: docs
    versions = current_source_versions(kb)
    store = MemoryStore(tmp_path / "m.db")
    store.put("alice", "preference/source", "SOURCE_SPECIFIC", {"p1": "v1", "pdf:p1": versions["pdf:p1"]})
    pdf.write_bytes(b"image-only revision")
    llm = ScriptedLLM([answer("INSUFFICIENT_EVIDENCE: unknown")])
    result = ResearchRunner(kb, llm, memory_store=store, memory_owner="alice").run("q")
    assert not result["state"]["recalled_notes"]
    assert "SOURCE_SPECIFIC" not in json.dumps([c["messages"] for c in llm.calls])


def test_stale_preferences_do_not_crowd_out_valid_preference(tmp_path):
    store = MemoryStore(tmp_path / "m.db")
    store.put("alice", "preference/valid", "VALID")
    for i in range(3):
        store.put("alice", f"preference/stale{i}", "bad", {"p1": "old"})
    notes, skipped = store.preferences("alice", {"p1": "v1"})
    assert [n["name"] for n in notes] == ["preference/valid"] and skipped == 3


def test_memory_http_is_explicit_owner_scoped_and_applies_to_new_sessions(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from corecoder.rag.web import create_app

    store = MemoryStore(tmp_path / "web.db")
    store.put("bob", "preference/private", "BOB_PRIVATE")
    llms = []

    def factory():
        llm = ScriptedLLM([answer("INSUFFICIENT_EVIDENCE: notes are not paper evidence")])
        llms.append(llm)
        return llm

    app = create_app(Papers(), factory, tmp_path / "sessions", runner_options={"memory_store": store, "memory_owner": "alice"})
    c = TestClient(app)
    assert c.get("/api/memory").json()["notes"] == []
    saved = c.post("/api/memory", json={"name": "preference/classification", "text": "SPATIAL_TEMPORAL_FORMAT"})
    assert saved.status_code == 200 and saved.json()["revision"] == 1
    sid = c.post("/api/sessions", json={}).json()["session_id"]
    result = c.post(f"/api/sessions/{sid}/ask", json={"question": "q"})
    assert result.status_code == 200 and "SPATIAL_TEMPORAL_FORMAT" in json.dumps([c["messages"] for c in llms[-1].calls])
    assert "BOB_PRIVATE" not in json.dumps([c["messages"] for c in llms[-1].calls])
    assert c.post("/api/memory", json={"name": "x", "text": "x", "owner": "bob"}).status_code == 422
    assert c.post("/api/memory", json={"name": "x", "text": "x", "source_doc_ids": ["unknown"]}).status_code == 422
    assert c.post("/api/memory", json={"name": "preference/classification", "text": "NEW_FORMAT"}).json()["revision"] == 2
    assert c.request("DELETE", "/api/memory", json={"name": "preference/classification"}).json()["deleted"]
    assert c.get("/api/memory").json()["notes"] == []
    assert store.get("bob", "preference/private")["text"] == "BOB_PRIVATE"
    disabled = TestClient(
        create_app(Papers(), factory, tmp_path / "off", runner_options={"memory_store": store, "memory_enabled": False})
    )
    assert disabled.get("/api/memory").json() == {"enabled": False, "notes": []}
    assert disabled.post("/api/memory", json={"name": "x", "text": "y"}).status_code == 403


def test_probe_rejects_holdout_records_before_any_model_can_run(tmp_path):
    from examples.research.evaluate_query_rewrite import select_tasks

    path = tmp_path / "renamed_dev.jsonl"
    path.write_text(json.dumps({"split": "holdout"}) + "\n")
    with pytest.raises(ValueError, match="development tasks only"):
        select_tasks(path)


def test_inactive_null_clarification_is_normalized_without_relaxing_source_scope():
    r = ResearchRunner(Papers(), ScriptedLLM([]), doc_id="p1")
    data = json.loads(plan().content)
    data["clarification_question"] = None
    assert parse_plan(json.dumps(data), r, "What datasets does it use?", r.kb.list_documents())["clarification_question"] == ""
    data["doc_ids"] = ["p2"]
    with pytest.raises(ValueError, match="fixed document scope"):
        parse_plan(json.dumps(data), r, "What datasets does it use?", r.kb.list_documents())


def test_explicit_library_classification_cannot_lose_classification_policy():
    r = ResearchRunner(Papers(), ScriptedLLM([]))
    data = json.loads(plan(ids=("p1", "p2", "p3"), intent="comparison").content)
    parsed = parse_plan(json.dumps(data), r, "Classify the segmentation methods in this library", r.kb.list_documents())
    assert parsed["intent"] == "classification" and parsed["doc_ids"] == ["p1", "p2", "p3"]
