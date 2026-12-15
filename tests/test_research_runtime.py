"""Upstream behavior adapted to research; scripted models are not performance evidence."""

import json
import threading

from corecoder.hooks import Hooks
from corecoder.permissions import Permission
from corecoder.rag.research import ResearchRunner
from corecoder.rag.runtime import ResearchDispatchTool
from corecoder.tools.agent import AgentTool
from tests.test_research import FakeKB, ScriptedLLM, answer, call, chunk


def tasks(status="in_progress"):
    return [{"content": "Read the original evidence", "status": status}]


def test_original_todo_injection_isolation_and_restore(tmp_path):
    llm = ScriptedLLM([call("todo_write", {"tasks": tasks()}), answer("INSUFFICIENT_EVIDENCE: pending")])
    runner = ResearchRunner(FakeKB(), llm, upstream_features=True)
    assert runner.run("q")["runtime"]["tasks"] == tasks()
    assert "Read the original evidence" in llm.calls[-1]["messages"][0]["content"]
    assert not ResearchRunner(FakeKB(), ScriptedLLM([]), upstream_features=True).agent._todo._tasks
    path = tmp_path / "session.json"
    runner.save(path)
    restored = ResearchRunner.load(path, FakeKB(), ScriptedLLM([]))
    assert restored.upstream_features
    assert restored.agent._todo._tasks == tasks()


def test_plan_reads_sources_but_blocks_dispatch_write_and_bash(tmp_path):
    llm = ScriptedLLM(
        [
            call("read_section", {"chunk_id": "c1"}),
            call("write_file", {"file_path": "out.txt", "content": "no"}, "t2"),
            call("bash", {"command": "true"}, "t3"),
            call("agent", {"task": "q", "doc_id": "p1"}, "t4"),
            call("todo_write", {"tasks": tasks()}, "t5"),
            answer("Plan: inspect the experiment, then report."),
        ]
    )
    runner = ResearchRunner(FakeKB(), llm, upstream_features=True, workspace_root=tmp_path, permission=Permission(allow_all=True))
    runner.agent.plan_mode = True
    result = runner.run("plan")
    assert result["status"] == "planned"
    assert not (tmp_path / "out.txt").exists()
    assert len([e for e in result["trace"] if e.get("reason") == "plan_mode"]) == 3
    path = tmp_path / "s.json"
    runner.save(path)
    loaded = ResearchRunner.load(path, FakeKB(), ScriptedLLM([answer()]))
    assert loaded.agent.plan_mode
    loaded.agent.plan_mode = False
    assert loaded.run("approved")["status"] == "ok"


def test_upstream_hooks_veto_and_post_audit(tmp_path):
    hook = tmp_path / "veto.py"
    hook.write_text('import sys\nsys.stderr.write("blocked for test")\nsys.exit(2)\n')
    import sys

    hooks = Hooks([{"matcher": "search_documents", "command": f"{sys.executable} {hook}"}], [])
    kb = FakeKB()
    runner = ResearchRunner(
        kb,
        ScriptedLLM([call("search_documents", {"query": "q"}), call("read_section", {"chunk_id": "c1"}, "t2"), answer()]),
        upstream_features=True,
        hooks=hooks,
    )
    r = runner.run("q")
    assert r["status"] == "ok" and not kb.searches
    assert any(e["event"] == "hook_pre" and e["blocked"] for e in r["trace"])
    assert any(e["event"] == "hook_post" and e["tool"] == "read_section" for e in r["trace"])


def test_dispatch_reuses_dependency_waves_and_worker_isolation(monkeypatch):
    barrier = threading.Barrier(2)
    workers = []

    class ConcurrentKB(FakeKB):
        def search(self, *args, **kwargs):
            barrier.wait(timeout=3)
            return super().search(*args, **kwargs)

    def factory():
        model = ScriptedLLM(
            [call("search_documents", {"query": "accuracy"}), call("read_section", {"chunk_id": "c1"}, "t2"), answer()]
        )
        workers.append(model)
        return model

    count = []
    original = AgentTool._dependency_waves

    def waves(self, work):
        count.append(len(work))
        return original(self, work)

    monkeypatch.setattr(AgentTool, "_dependency_waves", waves)
    work = [{"name": "a", "task": "accuracy", "doc_id": "p1"}, {"name": "b", "task": "method", "doc_id": "p1"}]
    root = ScriptedLLM([call("agent", {"tasks": work}), call("read_section", {"chunk_id": "c1"}, "t2"), answer()])
    runner = ResearchRunner(
        ConcurrentKB(), root, upstream_features=True, top_k=2, model_factories={"research_subquestion": factory}
    )
    r = runner.run("compare")
    assert isinstance(runner.agent._tool_by_name["agent"], ResearchDispatchTool)
    assert count == [2] and r["status"] == "ok"
    assert all(search[1] == 2 for search in runner.kb.searches)
    assert r["usage"]["model_calls"] == 9
    assert r["usage"]["tool_calls"] == 6
    for model in workers:
        names = {t["function"]["name"] for t in model.calls[0]["tools"]}
        assert "todo_write" in names and "agent" not in names
        assert model.calls[0]["messages"] is not root.calls[0]["messages"]


def test_failed_dependency_skips_downstream_worker():
    created = []

    def factory():
        created.append(1)
        return ScriptedLLM([answer("INSUFFICIENT_EVIDENCE: not established")])

    work = [{"name": "a", "task": "q", "doc_id": "p1"}, {"name": "b", "task": "q", "doc_id": "p1", "depends_on": ["a"]}]
    root = ScriptedLLM([call("agent", {"tasks": work}), answer("INSUFFICIENT_EVIDENCE: worker failed")])
    r = ResearchRunner(FakeKB(), root, upstream_features=True, model_factories={"research_subquestion": factory}).run("q")
    assert r["status"] == "insufficient_evidence"
    assert len(created) == 1
    report = next(m["content"] for m in root.calls[-1]["messages"] if m["role"] == "tool")
    assert "Sub-agent skipped:" in report


def test_dispatch_refuses_scope_and_cycles_before_spawning():
    factory = lambda: (_ for _ in ()).throw(AssertionError("must not run"))
    llm = ScriptedLLM(
        [
            call("agent", {"task": "q", "doc_id": "p2"}),
            call(
                "agent",
                {
                    "tasks": [
                        {"name": "a", "task": "q", "doc_id": "p1", "depends_on": ["b"]},
                        {"name": "b", "task": "q", "doc_id": "p1", "depends_on": ["a"]},
                    ]
                },
                "t2",
            ),
            answer("INSUFFICIENT_EVIDENCE: invalid task"),
        ]
    )
    runner = ResearchRunner(
        FakeKB([chunk(), chunk("c2", "p2")]),
        llm,
        upstream_features=True,
        doc_id="p1",
        model_factories={"research_subquestion": factory},
    )
    assert runner.run("q")["status"] == "insufficient_evidence"
    outputs = [m["content"] for m in runner.agent.messages if m["role"] == "tool"]
    assert "outside" in outputs[0] and "cycle" in outputs[1]


def test_workspace_tools_permissions_paths_and_lightweight_undo(tmp_path, monkeypatch):
    from corecoder import checkpoints

    root = tmp_path / "workspace"
    root.mkdir()
    monkeypatch.setattr(checkpoints, "CHECKPOINTS_FILE", tmp_path / "checkpoints.json")
    monkeypatch.setattr(checkpoints, "_stack", [])
    monkeypatch.setattr(checkpoints, "_loaded", True)
    llm = ScriptedLLM(
        [
            call("write_file", {"file_path": "report.md", "content": "first"}),
            call("edit_file", {"file_path": "report.md", "old_string": "first", "new_string": "second"}, "t2"),
            call("read_file", {"file_path": "report.md"}, "t3"),
            call("undo_file_change", {}, "t4"),
            answer("INSUFFICIENT_EVIDENCE: workspace output is not paper evidence"),
        ]
    )
    runner = ResearchRunner(FakeKB(), llm, upstream_features=True, workspace_root=root, permission=Permission(allow_all=True))
    r = runner.run("write report")
    assert r["status"] == "insufficient_evidence"
    assert (root / "report.md").read_text() == "first"
    assert r["usage"]["tool_calls"] == 4
    outside = tmp_path / "outside.txt"
    outside.write_text("private")
    blocked = ResearchRunner(
        FakeKB(),
        ScriptedLLM(
            [
                call("read_file", {"file_path": str(outside)}),
                call("write_file", {"file_path": "blocked.txt", "content": "no"}, "t2"),
                call("bash", {"command": "true"}, "t3"),
                answer("INSUFFICIENT_EVIDENCE: denied"),
            ]
        ),
        upstream_features=True,
        workspace_root=root,
    )
    result = blocked.run("q")
    assert not (root / "blocked.txt").exists()
    replies = [m["content"] for m in blocked.agent.messages if m["role"] == "tool"]
    assert "private" not in json.dumps(replies)
    assert any("Permission denied" in x for x in replies)
    assert any(e["event"] == "tool_error" for e in result["trace"])


def test_workspace_symlink_escape_and_other_workspace_checkpoint(tmp_path, monkeypatch):
    from corecoder import checkpoints

    root = tmp_path / "workspace"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("private")
    (root / "link").symlink_to(outside)
    monkeypatch.setattr(checkpoints, "CHECKPOINTS_FILE", tmp_path / "stack.json")
    monkeypatch.setattr(checkpoints, "_stack", [])
    monkeypatch.setattr(checkpoints, "_loaded", True)
    checkpoints.record(outside)
    checkpoints.wrote(outside, b"private")
    runner = ResearchRunner(
        FakeKB(),
        ScriptedLLM(
            [call("grep", {"pattern": "."}), call("undo_file_change", {}, "t2"), answer("INSUFFICIENT_EVIDENCE: blocked")]
        ),
        upstream_features=True,
        workspace_root=root,
        permission=Permission(allow_all=True),
    )
    runner.run("q")
    replies = [m["content"] for m in runner.agent.messages if m["role"] == "tool"]
    assert "private" not in json.dumps(replies)
    assert "another workspace" in replies[-1]
    assert checkpoints.pending() == 1 and outside.read_text() == "private"


def test_bash_runs_in_workspace_with_original_checks(tmp_path):
    root = tmp_path / "workspace"
    runner = ResearchRunner(
        FakeKB(),
        ScriptedLLM(
            [
                call("bash", {"command": "pwd"}),
                call("bash", {"command": "rm -rf /"}, "t2"),
                answer("INSUFFICIENT_EVIDENCE: not a citation"),
            ]
        ),
        upstream_features=True,
        workspace_root=root,
        permission=Permission(allow_all=True),
    )
    runner.run("q")
    replies = [m["content"] for m in runner.agent.messages if m["role"] == "tool"]
    assert str(root) in replies[0]
    assert "Blocked" in replies[1]


def test_local_mcp_service_uses_upstream_client_permissions_and_hooks(tmp_path):
    import sys

    from corecoder.mcp import MCPClient
    from corecoder.rag.documents import chunk_documents, load_documents
    from corecoder.rag.embeddings import OfflineHashEmbedding
    from corecoder.rag.index import KnowledgeBase

    index = tmp_path / "index"
    source = tmp_path / "paper.md"
    source.write_text("# Results\n\nBoundary supervision preserves small objects.")
    kb = KnowledgeBase(index, OfflineHashEmbedding())
    kb.build(chunk_documents(load_documents(source)))
    client = MCPClient(
        "papers", sys.executable, ["-m", "corecoder.rag.mcp_server", "--index", str(index), "--backend", "offline"]
    )
    try:
        names = {t.name for t in client.tools}
        assert "mcp__papers__search_documents" in names
        # Explicitly approve only this configured tool; other MCP operations remain gated.
        permission = Permission()
        permission._always.add("mcp__papers__search_documents")
        llm = ScriptedLLM(
            [
                call("mcp__papers__search_documents", {"query": "boundary", "top_k": 2}),
                answer("INSUFFICIENT_EVIDENCE: external candidates need original reads"),
            ]
        )
        runner = ResearchRunner(kb, llm, upstream_features=True, mcp_tools=client.tools, permission=permission)
        assert {t.name for t in runner.agent.tools if t.name.startswith("mcp__")} == {"mcp__papers__search_documents"}
        unapproved = ResearchRunner(kb, ScriptedLLM([]), upstream_features=True, mcp_tools=client.tools)
        assert not any(t.name.startswith("mcp__") for t in unapproved.agent.tools)
        result = runner.run("q")
        assert result["status"] == "insufficient_evidence"
        assert any(e["event"] == "hook_post" and e["tool"] == "mcp__papers__search_documents" for e in result["trace"])
        tool_result = next(m["content"] for m in runner.agent.messages if m["role"] == "tool")
        assert "Boundary supervision" in tool_result
        assert not runner.evidence
        client.close()
        failed = ResearchRunner(
            kb,
            ScriptedLLM(
                [call("mcp__papers__search_documents", {"query": "q"}), answer("INSUFFICIENT_EVIDENCE: server unavailable")]
            ),
            upstream_features=True,
            mcp_tools=client.tools,
            permission=permission,
        )
        assert failed.run("q")["status"] == "insufficient_evidence"
        assert any(e["event"] == "tool_error" for e in failed.trace)
    finally:
        client.close()


def test_successful_dependency_reports_are_input_hints_not_parent_evidence():
    workers = []

    def factory():
        worker = ScriptedLLM([call("read_section", {"chunk_id": "c1"}), answer()])
        workers.append(worker)
        return worker

    work = [
        {"name": "source", "task": "read accuracy", "doc_id": "p1"},
        {"name": "check", "task": "check upstream finding", "doc_id": "p1", "depends_on": ["source"]},
    ]
    runner = ResearchRunner(
        FakeKB(),
        ScriptedLLM([call("agent", {"tasks": work}), answer()]),
        upstream_features=True,
        model_factories={"research_subquestion": factory},
    )
    r = runner.run("q")
    assert r["status"] == "invalid_citations" and not runner.evidence
    assert len(workers) == 2
    assert "Completed upstream reports:" in workers[1].calls[0]["messages"][1]["content"]
    assert "must_read_original" in workers[1].calls[0]["messages"][1]["content"]


def test_workspace_completion_is_not_research_success(tmp_path, monkeypatch):
    from corecoder import checkpoints

    monkeypatch.setattr(checkpoints, "CHECKPOINTS_FILE", tmp_path / "stack.json")
    monkeypatch.setattr(checkpoints, "_stack", [])
    monkeypatch.setattr(checkpoints, "_loaded", True)
    runner = ResearchRunner(
        FakeKB(),
        ScriptedLLM(
            [call("write_file", {"file_path": "report.txt", "content": "ok"}), answer("OPERATION_COMPLETE: report written")]
        ),
        upstream_features=True,
        workspace_root=tmp_path / "out",
        permission=Permission(allow_all=True),
    )
    assert runner.run("write")["status"] == "operation_complete"
    assert (tmp_path / "out/report.txt").read_text() == "ok"
    runner2 = ResearchRunner(
        FakeKB(),
        ScriptedLLM([answer("OPERATION_COMPLETE: no tool was executed")]),
        upstream_features=True,
        workspace_root=tmp_path / "out",
    )
    assert runner2.run("q")["status"] == "missing_citations"


def test_cli_plan_approval_and_workspace_options(tmp_path, monkeypatch, capsys):
    from corecoder import checkpoints
    from corecoder.rag.cli import main
    from corecoder.rag.config import ResearchConfig

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EVIDENCEDESK_API_KEY", "test-only")
    monkeypatch.setenv("EVIDENCEDESK_MODEL", "scripted")
    monkeypatch.setattr(checkpoints, "CHECKPOINTS_FILE", tmp_path / "stack.json")
    monkeypatch.setattr(checkpoints, "_stack", [])
    monkeypatch.setattr(checkpoints, "_loaded", True)
    common = ["--backend", "offline", "--index", str(tmp_path / "index")]
    source = tmp_path / "paper.md"
    source.write_text("# Results\n\nA test paper.")
    assert main(["ingest", str(source), *common]) == 0
    capsys.readouterr()
    scripts = [
        [call("todo_write", {"tasks": tasks()}), answer("Plan: export a report.")],
        [
            call("write_file", {"file_path": "report.txt", "content": "created by approved test"}),
            answer("OPERATION_COMPLETE: report saved"),
        ],
    ]
    monkeypatch.setattr(ResearchConfig, "make_llm", lambda self: ScriptedLLM(scripts.pop(0)))
    path = tmp_path / "session.json"
    workspace = tmp_path / "work"
    assert main(["ask", "plan export", *common, "--workspace", str(workspace), "--session", str(path), "--plan"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "planned"
    assert (
        main(
            [
                "ask",
                "approved",
                *common,
                "--workspace",
                str(workspace),
                "--session",
                str(path),
                "--approve-plan",
                "--allow-tool",
                "write_file",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["status"] == "operation_complete"
    assert (workspace / "report.txt").read_text() == "created by approved test"
    assert main(["undo", "--workspace", str(workspace)]) == 0
    capsys.readouterr()
    assert not (workspace / "report.txt").exists()


def test_integrated_fixed_rag_runs_hooks():
    r = ResearchRunner(FakeKB(), ScriptedLLM([answer()]), mode="fixed", upstream_features=True).run("accuracy")
    assert r["status"] == "ok"
    assert [e["tool"] for e in r["trace"] if e["event"] == "hook_post"] == ["search_documents", "read_section"]


def test_dispatch_factory_error_never_exposes_private_body():
    def broken():
        raise RuntimeError("PRIVATE_API_SECRET")

    runner = ResearchRunner(
        FakeKB(),
        ScriptedLLM([call("agent", {"task": "q", "doc_id": "p1"}), answer("INSUFFICIENT_EVIDENCE: worker unavailable")]),
        upstream_features=True,
        model_factories={"research_subquestion": broken},
    )
    result = runner.run("q")
    assert result["status"] == "insufficient_evidence"
    assert "PRIVATE_API_SECRET" not in json.dumps(runner.agent.messages)
    assert "PRIVATE_API_SECRET" not in json.dumps(result)


def test_repository_hook_example_protects_config_and_logs_metadata(tmp_path, monkeypatch):
    import shlex
    import sys
    from pathlib import Path

    script = Path("examples/research_hook.py").resolve()
    command = " ".join(shlex.quote(x) for x in (sys.executable, str(script)))
    hooks = Hooks([{"matcher": "write_file", "command": command + " pre"}], [{"matcher": "*", "command": command + " post"}])
    monkeypatch.chdir(tmp_path)
    assert "protects" in hooks.run_pre("write_file", {"file_path": ".env"})
    assert hooks.run_pre("write_file", {"file_path": "report.md"}) is None
    hooks.run_post("read_section", {}, "PRIVATE_BODY")
    metadata = (tmp_path / ".evidencedesk/hook_events.jsonl").read_text()
    assert "read_section" in metadata and "PRIVATE_BODY" not in metadata


def test_dispatch_can_be_disabled_without_disabling_todo_and_hooks():
    runner = ResearchRunner(
        FakeKB(),
        ScriptedLLM([call("todo_write", {"tasks": tasks()}), answer("INSUFFICIENT_EVIDENCE: planned steps only")]),
        upstream_features=True,
        _allow_dispatch=False,
    )
    assert "agent" not in runner.agent._tool_by_name
    assert "todo_write" in runner.agent._tool_by_name
    result = runner.run("q")
    assert result["runtime"]["tasks"] == tasks()
    assert any(e["event"] == "todo_updated" for e in result["trace"])
    assert any(e["event"] == "hook_post" for e in result["trace"])


def test_mcp_scope_is_preserved_before_remote_execution():
    from corecoder.mcp import MCPTool

    class Client:
        name = "papers"
        call_timeout = 60

        def __init__(self):
            self.calls = []

        def call_tool(self, name, args):
            self.calls.append(dict(args))
            return json.dumps({"data": "candidate only"})

    client = Client()
    search = MCPTool(
        client,
        {
            "name": "search_documents",
            "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}, "doc_id": {"type": "string"}}},
        },
    )
    read = MCPTool(
        client, {"name": "read_section", "inputSchema": {"type": "object", "properties": {"chunk_id": {"type": "string"}}}}
    )
    permission = Permission(allow_all=True)
    model = ScriptedLLM(
        [
            call(search.name, {"query": "q", "doc_id": "p2"}),
            call(read.name, {"chunk_id": "c2"}, "t2"),
            call(search.name, {"query": "q"}, "t3"),
            answer("INSUFFICIENT_EVIDENCE: external hints only"),
        ]
    )
    runner = ResearchRunner(
        FakeKB([chunk(), chunk("c2", "p2")]),
        model,
        doc_id="p1",
        upstream_features=True,
        mcp_tools=[search, read],
        permission=permission,
    )
    result = runner.run("q")
    assert result["status"] == "insufficient_evidence"
    assert client.calls == [{"query": "q", "doc_id": "p1"}]
    assert len([e for e in result["trace"] if e["event"] == "tool_error"]) == 2
