"""Nested tool budgets, source permissions and owner-bound memory contracts."""

import json

from corecoder.rag.config import ResearchConfig
from corecoder.rag.memory import MemoryStore
from corecoder.rag.research import ResearchRunner
from tests.test_research import FakeKB, ScriptedLLM, answer, call, chunk


class PaperKB(FakeKB):
    def document_chunks(self, doc_id):
        return [dict(c) for c in self.chunks.values() if c["doc_id"] == doc_id]


def test_summary_is_separate_model_not_parent_read_evidence():
    summary = ScriptedLLM([answer("Method A, 83 percent [[c1]]")])
    main = ScriptedLLM([call("summarize_paper", {"doc_id": "p1"}), answer()])
    runner = ResearchRunner(PaperKB(), main, model_factories={"summarize_paper": lambda: summary})
    result = runner.run("Summarize paper")
    assert result["status"] == "invalid_citations"
    assert result["usage"]["model_calls"] == 3
    assert len(summary.calls) == 1
    assert not runner.evidence
    report = json.loads(next(m["content"] for m in runner.agent.messages if m["role"] == "tool"))
    assert report["status"] == "ok"
    assert report["must_read_original"]
    assert report["candidate_chunk_ids"] == ["c1"]


def test_summary_then_original_read_is_valid():
    main = ScriptedLLM([call("summarize_paper", {"doc_id": "p1"}), call("read_section", {"chunk_id": "c1"}, "t2"), answer()])
    runner = ResearchRunner(PaperKB(), main, model_factories={"summarize_paper": lambda: ScriptedLLM([answer()])})
    result = runner.run("Summarize")
    assert result["status"] == "ok"
    assert result["usage"]["model_calls"] == 4


def test_subresearch_is_scoped_nonrecursive_and_charged():
    child = ScriptedLLM([call("read_section", {"chunk_id": "c2"}), call("read_section", {"chunk_id": "c1"}, "t2"), answer()])
    main = ScriptedLLM(
        [
            call("research_subquestion", {"doc_id": "p1", "question": "accuracy"}),
            call("read_section", {"chunk_id": "c1"}, "t2"),
            answer(),
        ]
    )
    runner = ResearchRunner(PaperKB([chunk(), chunk("c2", "p2")]), main, model_factories={"research_subquestion": lambda: child})
    r = runner.run("Investigate")
    assert r["status"] == "ok"
    assert r["usage"]["model_calls"] == 6
    assert r["usage"]["tool_calls"] == 4  # two parent and two child tools
    report = json.loads(next(m["content"] for m in runner.agent.messages if m["role"] == "tool"))
    assert report["candidate_chunk_ids"] == ["c1"]
    assert any(e["event"] == "tool_refused" for e in report["child_trace"])
    child_tools = child.calls[0]["tools"]
    assert {t["function"]["name"] for t in child_tools} == {"search_documents", "read_section", "get_neighbor_chunks"}


def test_nested_request_cannot_reset_parent_budget():
    child = ScriptedLLM([answer("INSUFFICIENT_EVIDENCE: missing")])
    main = ScriptedLLM([call("research_subquestion", {"doc_id": "p1", "question": "q"})])
    r = ResearchRunner(PaperKB(), main, max_calls=1, model_factories={"research_subquestion": lambda: child}).run("q")
    assert r["status"] == "stopped"
    assert r["usage"]["model_calls"] == 1
    assert not child.calls


def test_summary_unknown_scope_and_oversized_inputs_fail_before_call():
    model = ScriptedLLM([])
    main = ScriptedLLM(
        [
            call("summarize_paper", {"doc_id": "p2"}),
            call("summarize_paper", {"doc_id": "p1"}, "t2"),
            answer("INSUFFICIENT_EVIDENCE: missing"),
        ]
    )
    kb = PaperKB([chunk(text="many tokens " * 20000), chunk("c2", "p2")])
    r = ResearchRunner(kb, main, doc_id="p1", model_factories={"summarize_paper": lambda: model}).run("q")
    assert r["status"] == "insufficient_evidence"
    assert len([e for e in r["trace"] if e["event"] == "tool_refused"]) == 2
    assert not model.calls


def test_preferences_preload_only_explicit_namespace_and_refresh(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    store.put("alice", "preference/style", "Use concise English.")
    store.put("alice", "research-note", "Do not preload this automatically.")
    store.put("bob", "preference/private", "SECRET")
    llm = ScriptedLLM([answer("INSUFFICIENT_EVIDENCE: unknown"), answer("INSUFFICIENT_EVIDENCE: unknown")])
    runner = ResearchRunner(PaperKB(), llm, memory_store=store, memory_owner="alice")
    r = runner.run("q")
    assert [n["name"] for n in r["state"]["recalled_notes"]] == ["preference/style"]
    prompt = llm.calls[0]["messages"][0]["content"]
    assert "Use concise English." in prompt and "SECRET" not in prompt
    assert "Do not preload" not in prompt
    store.delete("alice", "preference/style")
    assert not runner.run("q")["state"]["recalled_notes"]


def test_memory_keyword_tool_is_owner_bound_read_only_and_not_evidence(tmp_path):
    store = MemoryStore(tmp_path / "m.db")
    store.put("alice", "segmentation", "Boundary research", {"p1": "v1"})
    store.put("alice", "stale", "Boundary wrong version", {"p1": "v0"})
    store.put("bob", "hidden", "Boundary SECRET")
    main = ScriptedLLM([call("recall_memory", {"query": "Boundary"}), answer()])
    runner = ResearchRunner(PaperKB(), main, memory_store=store, memory_owner="alice")
    r = runner.run("q")
    assert r["status"] == "invalid_citations"
    report = json.loads(next(m["content"] for m in runner.agent.messages if m["role"] == "tool"))
    assert [n["name"] for n in report["notes"]] == ["segmentation"]
    assert report["stale_skipped"] == 1
    assert "SECRET" not in json.dumps(report)
    assert store.search("alice", "%'") == []


def test_preference_limits_and_stale_skip(tmp_path):
    store = MemoryStore(tmp_path / "m.db")
    for i in range(5):
        store.put("alice", f"preference/{i}", "x" * 1000)
    store.put("alice", "preference/overlong", "x" * 5000)
    notes, skipped = store.preferences("alice")
    assert len(notes) == 3 and skipped == 3
    assert sum(len(n["text"]) for n in notes) <= 3000
    store.put("alice", "preference/stale", "Wrong source", {"p1": "v0"})
    runner = ResearchRunner(
        PaperKB(), ScriptedLLM([answer("INSUFFICIENT_EVIDENCE: unknown")]), memory_store=store, memory_owner="alice"
    )
    assert all(n["name"] != "preference/stale" for n in runner.run("q")["state"]["recalled_notes"])


def test_model_names_from_configuration():
    config = ResearchConfig("deepseek-chat", "test-only", "https://example.com/v1")
    factories = config.tool_factories({"SJTU_MODEL5": "qwen3.8-27b"})
    assert factories["summarize_paper"].__self__.model == "qwen3.8-27b"
    assert factories["research_subquestion"].__self__.model == "deepseek-chat"


def test_child_tools_share_parent_tool_cap():
    child = ScriptedLLM([call("read_section", {"chunk_id": "c1"})])
    main = ScriptedLLM([call("research_subquestion", {"doc_id": "p1", "question": "q"})])
    r = ResearchRunner(PaperKB(), main, max_tool_calls=1, model_factories={"research_subquestion": lambda: child}).run("q")
    assert r["status"] == "stopped"
    assert r["stop_reason"] == "tool_call_limit"
    assert r["usage"]["tool_calls"] == 1


def test_mixed_model_single_price_is_refused_without_charge():
    model = ScriptedLLM([])
    main = ScriptedLLM([call("summarize_paper", {"doc_id": "p1"}), answer("INSUFFICIENT_EVIDENCE: unavailable")])
    r = ResearchRunner(PaperKB(), main, input_price=1, output_price=1, model_factories={"summarize_paper": lambda: model}).run(
        "q"
    )
    assert r["status"] == "insufficient_evidence"
    assert not model.calls
    assert any("per-model pricing" in e.get("reason", "") for e in r["trace"])


def test_tools_disabled_by_default_and_fixed_arm_has_no_delegation():
    llm = ScriptedLLM([])
    r = ResearchRunner(PaperKB(), llm)
    assert len(r.agent.tools) == 3
    fixed = ResearchRunner(PaperKB(), llm, mode="fixed", model_factories={"summarize_paper": lambda: llm})
    assert len(fixed.agent.tools) == 3


def test_cli_ask_installs_models_and_memory_without_affecting_compare(tmp_path, monkeypatch, capsys):
    from corecoder.rag.cli import main

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EVIDENCEDESK_API_KEY", "test-only")
    monkeypatch.setenv("EVIDENCEDESK_MODEL", "deepseek-chat")
    monkeypatch.setenv("EVIDENCEDESK_SUMMARY_MODEL", "qwen3.8-27b")
    source = tmp_path / "paper.md"
    source.write_text("# Findings\n\nNo measured energy use.")
    common = ["--backend", "offline", "--index", str(tmp_path / "index")]
    assert main(["ingest", str(source), *common]) == 0
    capsys.readouterr()
    store = MemoryStore(tmp_path / ".evidencedesk/memory.sqlite")
    store.put("local", "preference/style", "Use concise English")
    backends = []

    def make(self):
        backend = ScriptedLLM([answer("INSUFFICIENT_EVIDENCE: no source")])
        backends.append(backend)
        return backend

    monkeypatch.setattr(ResearchConfig, "make_llm", make)
    assert main(["ask", "q", *common]) == 0
    capsys.readouterr()
    call0 = backends[0].calls[0]
    assert {t["function"]["name"] for t in call0["tools"]} == {
        "search_documents",
        "read_section",
        "get_neighbor_chunks",
        "summarize_paper",
        "research_subquestion",
        "recall_memory",
        "todo_write",
        "agent",
    }
    assert "Use concise English" in call0["messages"][0]["content"]
    assert main(["ask", "q", "--basic-tools", *common]) == 0
    capsys.readouterr()
    assert len(backends[1].calls[0]["tools"]) == 3
    assert "Use concise English" not in backends[1].calls[0]["messages"][0]["content"]


def test_summary_sdk_retries_charge_parent_request_budget(monkeypatch):
    from openai import OpenAI

    try:
        import httpx2 as httpx
    except ImportError:
        import httpx
    from corecoder.llm import LLM

    monkeypatch.setattr("corecoder.rag.research.time.sleep", lambda _: None)
    requests = []

    def respond(request):
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(503, json={"error": {"message": "PRIVATE_PROVIDER_BODY", "type": "server_error"}})
        return httpx.Response(
            200,
            json={
                "id": "summary",
                "object": "chat.completion",
                "created": 0,
                "model": "summary-model",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "83 percent [[c1]]"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40},
            },
        )

    model = LLM("summary-model", "test-only", max_tokens=100)
    model.client = OpenAI(api_key="test-only", max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(respond)))
    parent = ResearchRunner(
        PaperKB(),
        ScriptedLLM([call("summarize_paper", {"doc_id": "p1"}), answer("INSUFFICIENT_EVIDENCE: not independently read")]),
        max_calls=4,
        model_factories={"summarize_paper": lambda: model},
    )
    result = parent.run("summary")
    assert result["status"] == "insufficient_evidence"
    assert result["usage"]["model_calls"] == 4
    assert result["usage"]["provider_attempts"] == 2
    assert len(requests) == 2
    assert "PRIVATE_PROVIDER_BODY" not in json.dumps(result)
