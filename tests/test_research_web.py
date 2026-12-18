"""HTTP contract tests use scripted models, never a live API or downloaded model."""

import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from corecoder.rag.web import create_app
from tests.test_research import FakeKB, ScriptedLLM, answer, call


def client(tmp_path, factory=None):
    return TestClient(create_app(FakeKB(), factory or (lambda: ScriptedLLM([])), tmp_path))


def session(c):
    response = c.post("/api/sessions", json={"doc_id": "p1"})
    assert response.status_code == 200
    return response.json()["session_id"]


def events(response):
    return [json.loads(b.split("data: ", 1)[1]) for b in response.text.split("\n\n") if b.startswith("event: result")]


def test_web_read_search_citations_and_restore(tmp_path):
    batches = [
        [],
        [call("read_section", {"chunk_id": "c1"}), answer("83 percent [[c1]]")],
        [],
        [answer("The same paper reports 83 percent [[c1]]")],
    ]
    c = client(tmp_path, lambda: ScriptedLLM(batches.pop(0)))
    assert c.get("/").status_code == 200
    assert c.get("/api/documents").json()["documents"][0]["doc_id"] == "p1"
    sid = session(c)
    r = c.post(f"/api/sessions/{sid}/ask", json={"question": "What accuracy?"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    result = events(r)[0]
    assert result["status"] == "ok"
    assert result["citations"][0]["text"].startswith("Method A")
    assert "event: trace" in r.text
    # New application instance reads the saved session, not shared runner state.
    restored = client(tmp_path, lambda: ScriptedLLM(batches.pop(0)))
    state = restored.get(f"/api/sessions/{sid}").json()
    assert state["state"]["current_doc_id"] == "p1"
    assert state["citations"][0]["chunk_id"] == "c1"
    r = restored.post(f"/api/sessions/{sid}/ask", json={"question": "And that paper?"})
    assert events(r)[0]["status"] == "ok"
    assert (tmp_path / f"{sid}.run.json").exists()
    assert len(list(tmp_path.glob(f"{sid}.*.run.json"))) == 2


def test_web_validation_isolation_and_origin(tmp_path):
    c = client(tmp_path)
    a, b = session(c), session(c)
    assert a != b
    assert c.get(f"/api/sessions/{b}").json()["messages"] == []
    assert c.post("/api/sessions", json={"doc_id": "unknown"}).status_code == 422
    assert c.post("/api/sessions", json={"mode": "bash"}).status_code == 422
    assert c.post("/api/sessions", json={}, headers={"Origin": "https://evil.example"}).status_code == 403
    assert c.get("/api/documents", headers={"Host": "evil.example"}).status_code == 400
    assert c.get("/api/sessions/not-a-session").status_code == 404
    assert c.post(f"/api/sessions/{a}/ask", json={"question": " "}).status_code == 422
    assert c.post(f"/api/sessions/{a}/ask", json={"question": "q", "shell": "ls"}).status_code == 422
    (tmp_path / f"{a}.json").write_text("broken json")
    assert c.get(f"/api/sessions/{a}").status_code == 409
    assert c.post(f"/api/sessions/{a}/ask", json={"question": "q"}).status_code == 409


def test_web_provider_error_redacted_and_releases_slot(tmp_path):
    c = client(tmp_path)
    sid = session(c)
    # Empty scripted provider raises; only sanitized runner error is exposed.
    r = c.post(f"/api/sessions/{sid}/ask", json={"question": "q"})
    assert events(r)[0]["status"] == "error"
    assert c.get(f"/api/sessions/{sid}").status_code == 200


def test_busy_session_and_global_limit(tmp_path):
    import concurrent.futures
    import threading

    started = threading.Barrier(3)
    release = threading.Event()

    def block(_):
        started.wait(timeout=5)
        assert release.wait(timeout=5)
        return answer("INSUFFICIENT_EVIDENCE: not established")

    c = client(tmp_path, lambda: ScriptedLLM([block]))
    a, b, third = session(c), session(c), session(c)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(c.post, f"/api/sessions/{sid}/ask", json={"question": "q"}) for sid in (a, b)]
        try:
            started.wait(timeout=5)
            assert c.post(f"/api/sessions/{a}/ask", json={"question": "q"}).status_code == 409
            assert c.post(f"/api/sessions/{third}/ask", json={"question": "q"}).status_code == 429
        finally:
            release.set()
        assert all(events(f.result())[0]["status"] == "insufficient_evidence" for f in futures)
    assert c.get(f"/api/sessions/{a}").status_code == 200


def test_web_empty_retrieval_and_timeout_are_distinct(tmp_path):
    providers = [[], [answer("INSUFFICIENT_EVIDENCE: no matching source")], [], [TimeoutError("private-provider-body")]]
    c = client(tmp_path, lambda: ScriptedLLM(providers.pop(0)))
    sid = c.post("/api/sessions", json={"mode": "fixed", "doc_id": "p1"}).json()["session_id"]
    r = c.post(f"/api/sessions/{sid}/ask", json={"question": "missing"})
    assert events(r)[0]["status"] == "insufficient_evidence"
    second = session(c)
    r = c.post(f"/api/sessions/{second}/ask", json={"question": "q"})
    assert events(r)[0]["status"] == "error"
    assert "private-provider-body" not in r.text


def test_disconnect_keeps_bounded_worker_and_persists(tmp_path):
    import socket
    import threading
    import time

    import httpx
    import uvicorn

    release, entered = threading.Event(), threading.Event()

    def delayed(_):
        entered.set()
        assert release.wait(timeout=5)
        return answer("INSUFFICIENT_EVIDENCE: no supported measurement")

    app = create_app(FakeKB(), lambda: ScriptedLLM([delayed]), tmp_path)
    server = uvicorn.Server(uvicorn.Config(app, log_level="critical", lifespan="off"))
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen()
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    try:
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.02)
        assert server.started
        with httpx.Client(base_url=f"http://127.0.0.1:{sock.getsockname()[1]}", trust_env=False, timeout=5) as c:
            sid = c.post("/api/sessions", json={}).json()["session_id"]
            with c.stream("POST", f"/api/sessions/{sid}/ask", json={"question": "q"}) as r:
                assert next(r.iter_lines()) == "event: started"
                assert entered.wait(timeout=3)
            release.set()
            for _ in range(100):
                restored = c.get(f"/api/sessions/{sid}")
                if restored.status_code == 200:
                    break
                time.sleep(0.02)
            assert restored.status_code == 200
            assert "INSUFFICIENT_EVIDENCE" in restored.json()["messages"][-1]["content"]
    finally:
        release.set()
        server.should_exit = True
        thread.join(timeout=5)
        sock.close()
    assert not thread.is_alive()


def test_web_plan_todo_approval_and_restore(tmp_path):
    scripts = [
        [],
        [call("todo_write", {"tasks": [{"content": "Read results", "status": "pending"}]}), answer("Plan: read the results.")],
        [],
        [],
        [
            call("read_section", {"chunk_id": "c1"}),
            call("todo_write", {"tasks": [{"content": "Read results", "status": "done"}]}, "t2"),
            answer(),
        ],
    ]
    c = TestClient(create_app(FakeKB(), lambda: ScriptedLLM(scripts.pop(0)), tmp_path, {"upstream_features": True}))
    sid = c.post("/api/sessions", json={"doc_id": "p1", "plan_mode": True}).json()["session_id"]
    result = events(c.post(f"/api/sessions/{sid}/ask", json={"question": "Plan research"}))[0]
    assert result["status"] == "planned"
    assert result["runtime"]["tasks"][0]["status"] == "pending"
    state = c.get(f"/api/sessions/{sid}").json()
    assert state["runtime"]["plan_mode"]
    approved = c.post(f"/api/sessions/{sid}/plan", json={"enabled": False})
    assert approved.status_code == 200 and not approved.json()["plan_mode"]
    result = events(c.post(f"/api/sessions/{sid}/ask", json={"question": "approved, continue"}))[0]
    assert result["status"] == "ok" and result["runtime"]["tasks"][0]["status"] == "done"


def test_web_switches_models_per_turn_without_losing_session_or_evidence(tmp_path):
    seen = []

    def factory(name):
        def check(request):
            seen.append(name)
            if name == "deepseek-chat":
                # The second model receives the actual first turn, not a fresh chat.
                assert "First question" in json.dumps(request["messages"])
                assert "Qwen reply" in json.dumps(request["messages"])
            return answer(f"{name} reply [[c1]]")

        return lambda: ScriptedLLM([call("read_section", {"chunk_id": "c1"}), check])

    default = factory("primary")
    choices = {
        "default": {"name": "primary", "factory": default},
        "qwen": {"name": "qwen", "factory": factory("Qwen")},
        "ds": {"name": "deepseek-chat", "factory": factory("deepseek-chat")},
        "ds_reasoner": {"name": "deepseek-reasoner", "factory": factory("deepseek-reasoner")},
    }
    c = TestClient(create_app(FakeKB(), default, tmp_path, model_choices=choices))
    limits = {
        "max_calls": 20,
        "max_rounds": 12,
        "max_tool_calls": 36,
        "max_seconds": 300,
        "max_total_tokens": 120000,
        "max_output_tokens": 2048,
    }
    assert c.get("/api/models").json() == {
        "models": [{"id": key, "name": value["name"]} for key, value in choices.items()],
        "limits": limits,
    }
    sid = session(c)
    for key, question, name in [
        ("qwen", "First question", "qwen"),
        ("ds", "Follow up", "deepseek-chat"),
        ("ds_reasoner", "Reasoner follow up", "deepseek-reasoner"),
        ("default", "Final question", "primary"),
    ]:
        result = events(c.post(f"/api/sessions/{sid}/ask", json={"question": question, "model": key}))[0]
        assert result["status"] == "ok", (key, result["stop_reason"], result["trace"][-3:])
        assert result["model"] == key and result["model_name"] == name
        assert all(result["limits"][key] == value for key, value in limits.items())
        assert result["citations"][0]["chunk_id"] == "c1"
        run = json.loads((tmp_path / f"{sid}.{result['run_id']}.run.json").read_text())
        assert run["model"] == key and run["model_name"] == name
    assert seen == ["Qwen", "deepseek-chat", "deepseek-reasoner", "primary"]
    restored = c.get(f"/api/sessions/{sid}").json()
    assert len([m for m in restored["messages"] if m["role"] == "user"]) == 4
    assert restored["doc_id"] == "p1"


def test_web_rejects_unconfigured_models_and_credential_overrides_without_calling_provider(tmp_path):
    calls = []

    def reply(_):
        calls.append(True)
        return answer("INSUFFICIENT_EVIDENCE: unknown")

    c = client(tmp_path, lambda: ScriptedLLM([reply]))
    sid = session(c)
    for model in ["ds", "ds_reasoner", "qwen", "unlisted-model", "https://attacker.example"]:
        assert c.post(f"/api/sessions/{sid}/ask", json={"question": "q", "model": model}).status_code == 422
    assert (
        c.post(f"/api/sessions/{sid}/ask", json={"question": "q", "model": "default", "api_key": "override"}).status_code == 422
    )
    assert calls == []
    # Rejected choices do not reserve the session slot, and old clients still use default.
    result = events(c.post(f"/api/sessions/{sid}/ask", json={"question": "q"}))[0]
    assert result["model"] == "default" and result["status"] == "insufficient_evidence"
    assert calls == [True]


@pytest.mark.parametrize("suffix", [" [[unread]]", " [[c_b10"])
def test_web_partial_citations_remain_visible_without_accepting_invalid_answer(tmp_path, suffix):
    c = client(tmp_path, lambda: ScriptedLLM([call("read_section", {"chunk_id": "c1"}), answer("Fact [[c1]]" + suffix)]))
    sid = session(c)
    result = events(c.post(f"/api/sessions/{sid}/ask", json={"question": "q"}))[0]
    assert result["status"] == "invalid_citations"
    assert [x["chunk_id"] for x in result["citations"]] == ["c1"]
    restored = c.get(f"/api/sessions/{sid}").json()
    assert restored["citation_status"] == "invalid_citations"
    assert [x["chunk_id"] for x in restored["citations"]] == ["c1"]
    assert c.get(f"/api/sessions/{sid}/citations/c1").json()["text"].startswith("Method A")
    assert c.get(f"/api/sessions/{sid}/citations/unread").status_code == 404


def test_web_history_citation_requires_read_cited_current_source_and_matching_owner(tmp_path):
    from tests.test_research import chunk

    kb = FakeKB([chunk(), chunk("c2", order=1)])
    scripts = [
        [],
        [call("read_section", {"chunk_id": "c1"}), call("read_section", {"chunk_id": "c2"}, "t2"), answer()],
        [answer("INSUFFICIENT_EVIDENCE: not established")],
    ]

    # GETs restore with empty providers and never perform generation.
    def factory():
        return ScriptedLLM(scripts.pop(0) if scripts else [])

    c = TestClient(create_app(kb, factory, tmp_path))
    sid = session(c)
    first = events(c.post(f"/api/sessions/{sid}/ask", json={"question": "first"}))[0]
    assert first["status"] == "ok"
    events(c.post(f"/api/sessions/{sid}/ask", json={"question": "second"}))
    assert c.get(f"/api/sessions/{sid}").json()["citations"] == []
    endpoint = f"/api/sessions/{sid}/citations/c1"
    assert c.get(endpoint).json()["chunk_id"] == "c1"
    assert c.get(f"/api/sessions/{sid}/citations/c2").status_code == 404  # Read, but never cited.
    other_sid = session(c)
    assert c.get(f"/api/sessions/{other_sid}/citations/c1").status_code == 404
    other = TestClient(create_app(kb, lambda: ScriptedLLM([]), tmp_path, {"memory_owner": "someone-else"}))
    assert other.get(endpoint).status_code == 409
    kb.chunks["c1"]["text"] = "Changed original source"
    assert c.get(endpoint).status_code == 409


def test_web_publishes_effective_budget_and_honors_explicit_overrides(tmp_path):
    limits = {
        "max_calls": 2,
        "max_rounds": 3,
        "max_tool_calls": 4,
        "max_seconds": 10,
        "max_total_tokens": 10000,
        "max_output_tokens": 256,
    }
    c = TestClient(
        create_app(
            FakeKB(),
            lambda: ScriptedLLM([answer("INSUFFICIENT_EVIDENCE: not established")]),
            tmp_path,
            {**limits, "memory_owner": "private-owner"},
        )
    )
    advertised = c.get("/api/models").json()["limits"]
    assert advertised == limits and "memory_owner" not in advertised
    sid = session(c)
    result = events(c.post(f"/api/sessions/{sid}/ask", json={"question": "q"}))[0]
    assert result["status"] == "insufficient_evidence"
    assert all(result["limits"][key] == value for key, value in limits.items())


def test_restore_keeps_per_answer_scope_and_rejects_later_reads(tmp_path):
    from tests.test_research_nlu_memory import Papers, plan

    batches = iter(
        [
            [plan(("p3",)), call("read_section", {"chunk_id": "c3"}), answer("Old [[c3]]")],
            [
                plan(("p1", "p2"), intent="comparison"),
                call("read_section", {"chunk_id": "c1"}),
                answer("Compare [[c1]] [[c3]] [[c2]]"),
            ],
            [plan(("p2",)), call("read_section", {"chunk_id": "c2"}), answer("New [[c2]]")],
        ]
    )

    def app():
        return TestClient(
            create_app(
                Papers(),
                lambda: ScriptedLLM([]),
                tmp_path,
                {"query_rewrite": True},
                {"default": {"name": "test", "factory": lambda: ScriptedLLM(next(batches))}},
            )
        )

    c = app()
    path = "/api/sessions/" + c.post("/api/sessions", json={}).json()["session_id"]
    first = events(c.post(path + "/ask", json={"question": "Explain RMem"}))[0]
    second = events(c.post(path + "/ask", json={"question": "Compare EMCAD and LiVOS"}))[0]
    assert first["status"] == "ok" and second["invalid_citations"] == ["c3", "c2"]
    restored = app().get(path).json()
    assert restored["citation_status"] == "invalid_citations"
    assert restored["invalid_citations"] == ["c3", "c2"]
    assert [r["chunk_id"] for r in restored["citations"]] == ["c1"]
    assert restored["messages"][-1]["turn"] == second["turn"]
    assert events(c.post(path + "/ask", json={"question": "Explain LiVOS"}))[0]["status"] == "ok"
    for cid in ["c2", "c3"]:
        assert c.get(f"{path}/citations/{cid}", params={"turn": second["turn"]}).status_code == 404
    assert c.get(path + "/citations/c3", params={"turn": first["turn"]}).status_code == 200
    assert c.get(path + "/citations/c1", params={"turn": 999}).status_code == 404


def test_web_bold_citation_uses_original_turn_after_restore(tmp_path):
    """Optional browser test with the real page and HTTP handlers, no external service."""
    playwright = pytest.importorskip("playwright.sync_api")

    c = client(tmp_path, lambda: ScriptedLLM([call("read_section", {"chunk_id": "c1"}), answer("**83% [[c1]]**")]))
    sid = session(c)
    path = f"/api/sessions/{sid}"
    turn = events(c.post(path + "/ask", json={"question": "Accuracy?"}))[0]["turn"]
    events(c.post(path + "/ask", json={"question": "Again?"}))

    def respond(route):
        response = c.get(route.request.url)
        route.fulfill(status=response.status_code, body=response.content, content_type=response.headers["content-type"])

    with playwright.sync_playwright() as pw:
        try:
            browser = pw.chromium.launch()
        except playwright.Error as exc:
            if "Executable doesn't exist" in str(exc):
                pytest.skip("Playwright Chromium is not installed")
            raise
        page = browser.new_page()
        page.route("http://testserver/**", respond)
        page.goto("http://testserver/")
        page.evaluate("id => localStorage.setItem('evidencedesk-session', id)", sid)
        page.click("#restore")
        buttons = page.locator("#history strong .cite")
        buttons.first.wait_for(timeout=5000)
        assert buttons.count() == 2
        with page.expect_response(f"http://testserver{path}/citations/c1?turn={turn}", timeout=5000) as opened:
            buttons.first.click()
        assert opened.value.ok
        page.locator(f'#sources details[open][data-turn="{turn}"]').wait_for(timeout=5000)
        browser.close()


def test_legacy_citation_still_opens_after_upgrade(tmp_path):
    c = client(tmp_path, lambda: ScriptedLLM([call("read_section", {"chunk_id": "c1"}), answer()]))
    sid = session(c)
    path = f"/api/sessions/{sid}"
    events(c.post(path + "/ask", json={"question": "Accuracy?"}))
    saved = tmp_path / f"{sid}.json"
    legacy = json.loads(saved.read_text())
    del legacy["citation_turns"]
    saved.write_text(json.dumps(legacy))
    assert c.get(path).json()["citation_status"] == "ok"
    assert c.get(path + "/citations/c1").status_code == 200
    assert c.get(path + "/citations/c1?turn=1").status_code == 404
    assert events(c.post(path + "/ask", json={"question": "Again?"}))[0]["turn"] == 1
    assert c.get(path + "/citations/c1?turn=1").status_code == 200


def test_web_assets_and_empty_index_message(tmp_path):
    from corecoder.rag.embeddings import OfflineHashEmbedding
    from corecoder.rag.index import KnowledgeBase

    kb = KnowledgeBase(tmp_path / "kb", OfflineHashEmbedding())
    c = TestClient(create_app(kb, lambda: ScriptedLLM([]), tmp_path / "sessions"))
    html = c.get("/").text
    for asset, media in [("/web.js", "text/javascript"), ("/web.css", "text/css")]:
        response = c.get(asset)
        assert asset in html and response.status_code == 200
        assert response.headers["content-type"].startswith(media)
    result = c.get("/api/documents")
    assert result.status_code == 503 and "figitout ingest" in result.json()["detail"]


def test_served_model_choices_follow_configuration(tmp_path, monkeypatch):
    import uvicorn

    from corecoder.rag.embeddings import OfflineHashEmbedding
    from corecoder.rag.index import KnowledgeBase
    from corecoder.rag.web import serve
    from tests.test_research import chunk

    monkeypatch.chdir(tmp_path)
    path = tmp_path / "kb"
    KnowledgeBase(path, OfflineHashEmbedding()).build([chunk()])
    values = {"EVIDENCEDESK_API_KEY": "local-only", "EVIDENCEDESK_MODEL": "primary"}
    monkeypatch.setattr("corecoder.rag.config.configuration", lambda _: values)
    monkeypatch.setattr("corecoder.rag.config.make_embedder", lambda _: OfflineHashEmbedding())
    apps = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: apps.append(app))

    def choices():
        serve(path, None, 8765)
        payload = TestClient(apps[-1]).get("/api/models").json()
        return {m["name"]: m["id"] for m in payload["models"]}

    assert choices() == {"primary": "default"}
    values["EVIDENCEDESK_WEB_MODELS"] = "alt, primary, org/extra,alt, "
    a = choices()
    assert set(a) == {"primary", "alt", "org/extra"}
    values["EVIDENCEDESK_WEB_MODELS"] = "org/extra,alt"
    assert choices() == a
