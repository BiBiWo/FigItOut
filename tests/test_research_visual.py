"""Real local PDF rendering; scripted model outputs are not vision accuracy evidence."""

import json
from pathlib import Path

import pytest

pytest.importorskip("pdfplumber")
pytest.importorskip("pypdfium2")
from corecoder.llm import LLMResponse
from corecoder.rag.documents import load_documents
from corecoder.rag.research import ResearchRunner, _model_input_tokens
from corecoder.rag.visual import VisualStore, parse_observation, prepare_visual_catalog
from tests.test_research import FakeKB, ScriptedLLM, answer, call, chunk


def small_pdf(path):
    stream = b"BT /F1 14 Tf 20 260 Td (Table 1. Measurements) Tj 0 -25 Td (Method A: 42.5) Tj ET"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 300] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
    ]
    data = b"%PDF-1.4\n"
    offsets = [0]
    for i, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(data)
    data += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets[1:]:
        data += f"{offset:010d} 00000 n \n".encode()
    data += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(data)


@pytest.fixture
def source(tmp_path):
    pdf = tmp_path / "paper.pdf"
    small_pdf(pdf)
    corpus = tmp_path / "papers.json"
    corpus.write_text(
        json.dumps(
            {
                "p1": {
                    "title": "Measurements paper",
                    "source_url": str(pdf),
                    "full_text": [
                        {"section_name": "PDF page 1", "page": 1, "paragraphs": ["Table 1. Measurements. Method A: 42.5."]}
                    ],
                }
            }
        )
    )
    regions = tmp_path / "regions.json"
    regions.write_text(
        json.dumps(
            [
                {
                    "file": "paper.pdf",
                    "page": 1,
                    "bbox": [10, 20, 350, 100],
                    "kind": "table",
                    "question": "LABEL_SECRET_123",
                    "expected_points": ["GOLD_SECRET_456"],
                }
            ]
        )
    )
    result = prepare_visual_catalog(corpus, tmp_path / "visuals", regions)
    assert result == {"documents": 1, "pages": 1, "regions": 1, "elements": 2}
    doc = load_documents(corpus)[0]
    record = {**chunk(), "source_version": doc.source_version, "source": str(pdf), "page": 1}
    kb = FakeKB([record])
    store = VisualStore(tmp_path / "visuals")
    identifier = next(k for k, v in store.records.items() if v["element_type"] == "table")
    return pdf, kb, store, identifier


def vision_answer(text="The printed value is 42.5."):
    return LLMResponse(content=json.dumps({"answer": text, "uncertainties": []}), prompt_tokens=300, completion_tokens=30)


def test_figure_caption_is_returned_and_registered_as_original_text(source):
    _, kb, store, identifier = source
    caption = store.records[identifier]["caption_context"]
    assert caption
    kb.chunks["c1"]["text"] = caption
    main = ScriptedLLM(
        [
            call("read_figure", {"visual_id": identifier, "question": "What value is printed?"}),
            answer(f"42.5. [[{identifier}]] [[c1]]"),
        ]
    )
    runner = ResearchRunner(kb, main, visual_store=store, model_factories={"read_figure": lambda: ScriptedLLM([vision_answer()])})
    result = runner.run("Read the value and its caption.")
    assert result["status"] == "ok" and "c1" in runner.evidence
    event = next(e for e in result["trace"] if e["event"] == "tool_end")
    assert event["result_ids"] == [identifier] and event["caption_result_ids"] == ["c1"]
    reply = next(m for m in main.calls[-1]["messages"] if m["role"] == "tool")
    payload = json.loads(reply["content"])
    assert payload["caption_read"] and payload["caption_evidence"][0]["text"] == caption
    assert payload["spatial_relations_from_image_only"] is True


@pytest.mark.parametrize(
    "question,expected",
    [
        ("Read Figure 4 on PDF page 4.", 4),
        ("按第 7 页回答。", 7),
        ("Compare PDF page 4 and PDF page 5.", None),
        ("Compare PDF page 4 or 5.", None),
        ("Compare PDF page 4-5.", None),
        ("对比第4页或5页。", None),
        ("Read Figure 4.", None),
    ],
)
def test_explicit_page_constraint_requires_one_page_and_one_paper(question, expected):
    from corecoder.rag.research import _requested_visual_page

    runner = ResearchRunner(FakeKB(), ScriptedLLM([]), doc_id="p1")
    runner._current_question = question
    assert _requested_visual_page(runner) == expected
    runner.doc_id = None
    assert _requested_visual_page(runner) is None


def test_visual_search_filters_page_before_ranking(source):
    _, kb, store, _identifier = source
    assert store.search("Measurements", kb, "p1", page=2) == []
    assert all(r["page"] == 1 for r in store.search("Measurements", kb, "p1", page=1))


def test_wrong_page_read_is_refused_without_a_vision_request(source):
    _, kb, store, identifier = source
    vision = ScriptedLLM([])
    main = ScriptedLLM(
        [
            call("read_figure", {"visual_id": identifier, "question": "Read value"}),
            answer("INSUFFICIENT_EVIDENCE: requested page unavailable."),
        ]
    )
    runner = ResearchRunner(kb, main, doc_id="p1", visual_store=store, model_factories={"read_figure": lambda: vision})
    result = runner.run("Read Table 1 on PDF page 2.")
    assert result["status"] == "insufficient_evidence" and not vision.calls and not runner.evidence
    assert any(e["event"] == "tool_refused" for e in result["trace"])


def test_previous_image_cannot_be_cited_for_a_different_explicit_page(source):
    _, kb, store, identifier = source
    runner = ResearchRunner(kb, ScriptedLLM([]), doc_id="p1", visual_store=store)
    runner.evidence[identifier] = store.source(identifier, kb, "p1")
    runner._current_question = "Read PDF page 2."
    assert runner._citation_result(f"A value [[{identifier}]]")[0] == "invalid_citations"


@pytest.mark.parametrize("mismatch", ["page", "doc_id", "text"])
def test_figure_caption_does_not_register_unmatched_sources(source, mismatch):
    _, kb, store, identifier = source
    kb.chunks["c1"]["text"] = store.records[identifier]["caption_context"]
    kb.chunks["c1"][mismatch] = {"page": 2, "doc_id": "p2", "text": "Different caption"}[mismatch]
    main = ScriptedLLM(
        [call("read_figure", {"visual_id": identifier, "question": "Read value"}), answer(f"42.5 [[{identifier}]]")]
    )
    # Keep the PDF catalogue's declared paper available when the text candidate belongs elsewhere.
    original_docs = kb.list_documents()
    kb.list_documents = lambda: [{**original_docs[0], "doc_id": "p1"}]
    runner = ResearchRunner(kb, main, visual_store=store, model_factories={"read_figure": lambda: ScriptedLLM([vision_answer()])})
    result = runner.run("Read value")
    assert result["status"] == "ok" and "c1" not in runner.evidence
    reply = next(m for m in main.calls[-1]["messages"] if m["role"] == "tool")
    assert json.loads(reply["content"])["caption_read"] is False


def test_catalog_is_source_only_and_rejects_stale_or_out_of_scope_sources(source):
    pdf, kb, store, identifier = source
    raw = (store.path / "catalog.json").read_text()
    assert "LABEL_SECRET" not in raw and "GOLD_SECRET" not in raw
    results = store.search("Measurements Method A", kb)
    assert results and results[0]["read_required"]
    evidence = store.source(identifier, kb)
    assert Path(evidence["image"]).read_bytes().startswith(b"\x89PNG")
    with pytest.raises(ValueError, match="outside"):
        store.source(identifier, kb, "another-paper")
    pdf.write_bytes(b"changed")
    with pytest.raises(ValueError, match="PDF changed"):
        store.source(identifier, kb)
    assert store.validate(evidence, kb) is False


def test_budgeted_vision_read_is_required_for_citation_and_survives_restore(source, tmp_path):
    pdf, kb, store, identifier = source
    model = ScriptedLLM([vision_answer()])
    main = ScriptedLLM(
        [
            call("read_figure", {"visual_id": identifier, "question": "What value is printed?"}),
            answer(f"The printed value is 42.5. [[{identifier}]]"),
        ]
    )
    runner = ResearchRunner(kb, main, visual_store=store, model_factories={"read_figure": lambda: model})
    assert runner._citation_result(f"42.5 [[{identifier}]]")[0] == "invalid_citations"
    result = runner.run("Read the table")
    assert result["status"] == "ok" and result["usage"]["model_calls"] == 3
    citation = result["citations"][0]
    assert citation["kind"] == "visual" and citation["observation_verified"] is False
    assert citation["bbox"] == [10, 20, 350, 100] and citation["image_sha256"]
    assert model.calls[0]["messages"][-1]["content"][-1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert any(e.get("image_count") == 1 for e in result["trace"])
    session = tmp_path / "session.json"
    runner.save(session)
    assert "base64," not in session.read_text()
    restored = ResearchRunner.load(
        session, kb, ScriptedLLM([]), visual_store=store, model_factories={"read_figure": lambda: model}
    )
    assert restored._citation_result(result["answer"])[0] == "ok"
    pdf.write_bytes(b"changed")
    with pytest.raises(ValueError, match="saved evidence"):
        ResearchRunner.load(session, kb, ScriptedLLM([]), visual_store=store)


def test_visual_read_shares_call_cap_and_does_not_register_bad_model_json(source):
    _, kb, store, identifier = source
    visual = ScriptedLLM([vision_answer()])
    controller = ScriptedLLM([call("read_figure", {"visual_id": identifier, "question": "Read value"})])
    runner = ResearchRunner(kb, controller, visual_store=store, model_factories={"read_figure": lambda: visual}, max_calls=1)
    result = runner.run("q")
    assert result["status"] == "stopped" and result["stop_reason"] == "model_call_limit"
    assert not visual.calls and not runner.evidence
    bad = ScriptedLLM([answer("not JSON")])
    controller = ScriptedLLM(
        [call("read_figure", {"visual_id": identifier, "question": "Read value"}), answer("INSUFFICIENT_EVIDENCE: unreadable")]
    )
    runner = ResearchRunner(kb, controller, visual_store=store, model_factories={"read_figure": lambda: bad})
    result = runner.run("q")
    assert result["status"] == "insufficient_evidence" and not runner.evidence


def test_image_preflight_does_not_tokenize_base64_and_schema_preserves_unknowns():
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Read this"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "x" * 1_000_000}},
            ],
        }
    ]
    tokens, count = _model_input_tokens(messages, None)
    assert count == 1 and 8192 < tokens < 8500
    assert parse_observation('```json\n{"answer":"Unknown","uncertainties":["Cannot read x"]}\n```')["uncertainties"]
    for value in ["{}", '{"answer":"x"}', '{"answer":"x","uncertainties":"none"}']:
        with pytest.raises(ValueError):
            parse_observation(value)


def test_web_serves_only_images_read_in_the_named_session(source, tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from corecoder.rag.web import create_app
    from tests.test_research_web import events

    _, kb, store, identifier = source
    batches = [[], [call("read_figure", {"visual_id": identifier, "question": "Read value"}), answer(f"42.5 [[{identifier}]]")]]

    def factory():
        return ScriptedLLM(batches.pop(0) if batches else [])

    app = create_app(
        kb,
        factory,
        tmp_path / "sessions",
        runner_options={"visual_store": store, "model_factories": {"read_figure": lambda: ScriptedLLM([vision_answer()])}},
    )
    client = TestClient(app)
    first = client.post("/api/sessions", json={}).json()["session_id"]
    endpoint = f"/api/sessions/{first}/figures/{identifier}"
    assert client.get(endpoint).status_code == 404
    result = events(client.post(f"/api/sessions/{first}/ask", json={"question": "Read value"}))[0]
    assert result["status"] == "ok"
    citation = client.get(f"/api/sessions/{first}/citations/{identifier}")
    assert citation.status_code == 200 and citation.json()["kind"] == "visual"
    assert citation.json()["chunk_id"] == identifier
    image = client.get(endpoint)
    assert image.status_code == 200 and image.headers["content-type"] == "image/png"
    assert image.content.startswith(b"\x89PNG")
    second = client.post("/api/sessions", json={}).json()["session_id"]
    assert client.get(f"/api/sessions/{second}/figures/{identifier}").status_code == 404
    assert client.get(f"/api/sessions/{first}/figures/fig_not-a-path").status_code == 404
    assert client.get(endpoint, headers={"Origin": "https://evil.example"}).status_code == 403


def test_mixed_price_visual_read_is_refused_before_provider_call(source):
    _, kb, store, identifier = source
    visual = ScriptedLLM([])
    controller = ScriptedLLM(
        [
            call("read_figure", {"visual_id": identifier, "question": "Read value"}),
            answer("INSUFFICIENT_EVIDENCE: separate vision pricing is unavailable"),
        ]
    )
    runner = ResearchRunner(
        kb, controller, visual_store=store, model_factories={"read_figure": lambda: visual}, input_price=1, output_price=1
    )
    result = runner.run("q")
    assert result["status"] == "insufficient_evidence" and not visual.calls and not runner.evidence
    assert any("per-model pricing" in e.get("reason", "") for e in result["trace"])


def test_vision_reasoning_stream_checks_deadline_without_exposing_reasoning(source):
    import time

    _, kb, store, identifier = source

    def over_deadline(kwargs):
        runner._deadline = time.monotonic() - 1
        kwargs["on_reasoning"]("private intermediate content")
        raise AssertionError("Deadline must stop the call")

    visual = ScriptedLLM([over_deadline])
    controller = ScriptedLLM([call("read_figure", {"visual_id": identifier, "question": "Read value"})])
    runner = ResearchRunner(kb, controller, visual_store=store, model_factories={"read_figure": lambda: visual})
    result = runner.run("q")
    assert result["status"] == "stopped" and result["stop_reason"] == "time_limit"
    assert result["usage"]["unreported_calls"] == 1 and not runner.evidence
    assert "private intermediate content" not in json.dumps(result)


def test_full_page_uses_renderer_bounds_despite_cross_library_rounding(source):
    _, kb, store, _ = source
    page_id = next(k for k, v in store.records.items() if v["element_type"] == "page")
    store.records[page_id]["bbox"][2] += 0.00001
    row = store.source(page_id, kb)
    assert row["bbox"] == [0.0, 0.0, 400.0, 300.0]


def test_one_citation_repair_reads_original_text_and_shares_budget(source):
    _, kb, store, identifier = source
    vision = ScriptedLLM([vision_answer()])
    main = ScriptedLLM(
        [
            call("read_figure", {"visual_id": identifier, "question": "Read value"}),
            answer(f"42.5 [[{identifier}]] and original text [[c1]]"),
            answer(f"The image reports 42.5 [[{identifier}]]; the text reports 83 percent [[c1]]."),
        ]
    )
    runner = ResearchRunner(kb, main, visual_store=store, model_factories={"read_figure": lambda: vision}, citation_repair=True)
    result = runner.run("Report the original text and image")
    assert result["status"] == "ok" and result["usage"]["model_calls"] == 4
    assert result["usage"]["tool_calls"] == 2
    assert {c["chunk_id"] for c in result["citations"]} == {identifier, "c1"}
    assert any(e["event"] == "citation_repair_start" and e["invalid_ids"] == ["c1"] for e in result["trace"])
    assert len([e for e in result["trace"] if e["event"] == "citation_repair_start"]) == 1
    assert len([m for m in runner.agent.messages if m["role"] == "user"]) == 1
    assert runner.agent.messages[-1]["content"] == result["answer"]


def test_text_citation_pdf_page_preview_does_not_register_visual_evidence(source, tmp_path):
    from fastapi.testclient import TestClient

    from corecoder.rag.web import create_app
    from tests.test_research_web import events

    pdf, kb, store, identifier = source
    folder = tmp_path / "sessions"

    def factory():
        return ScriptedLLM([call("read_section", {"chunk_id": "c1"}), answer()])

    client = TestClient(create_app(kb, factory, folder, {"visual_store": store}))
    sid = client.post("/api/sessions", json={"doc_id": "p1"}).json()["session_id"]
    endpoint = f"/api/sessions/{sid}/citations/c1/page"
    assert client.get(endpoint).status_code == 404
    result = events(client.post(f"/api/sessions/{sid}/ask", json={"question": "q"}))[0]
    assert result["status"] == "ok"
    saved = folder / f"{sid}.json"
    before = saved.read_bytes()
    response = client.get(endpoint)
    assert response.status_code == 200 and response.headers["content-type"] == "image/png"
    assert response.content.startswith(b"\x89PNG")
    assert saved.read_bytes() == before
    assert set(json.loads(before)["evidence"]) == {"c1"}
    assert client.get(f"/api/sessions/{sid}/figures/{identifier}").status_code == 404
    other = client.post("/api/sessions", json={"doc_id": "p1"}).json()["session_id"]
    assert client.get(f"/api/sessions/{other}/citations/c1/page").status_code == 404
    assert client.get(endpoint, headers={"Origin": "https://evil.example"}).status_code == 403
    pdf.write_bytes(b"changed original")
    assert client.get(endpoint).status_code == 409


def test_web_repeated_visual_citation_preserves_observations_and_page_scope(source, tmp_path):
    from fastapi.testclient import TestClient

    from corecoder.rag.web import create_app
    from tests.test_research_web import events

    pdf, kb, store, identifier = source

    def read(question):
        return call("read_figure", {"visual_id": identifier, "question": question})

    same_answer = f"Table 1 [[{identifier}]]"
    model = ScriptedLLM(
        [read("Method?"), answer(same_answer), read("Value?"), answer(same_answer), answer(f"Wrong page [[{identifier}]]")]
    )
    vision = ScriptedLLM([vision_answer("Method A"), vision_answer("42.5")])
    options = {"visual_store": store, "model_factories": {"read_figure": lambda: vision}}
    client = TestClient(create_app(kb, lambda: model, tmp_path / "sessions", options))
    path = "/api/sessions/" + client.post("/api/sessions", json={"doc_id": "p1"}).json()["session_id"]
    endpoint = f"{path}/citations/{identifier}"
    first, second, wrong = [
        events(client.post(path + "/ask", json={"question": q}))[0]
        for q in ["Method on PDF page 1?", "Value on PDF page 1?", "What about PDF page 2?"]
    ]
    assert first["status"] == second["status"] == "ok"
    assert wrong["status"] == "invalid_citations"
    assert client.get(endpoint).status_code == 200
    restored = client.get(path).json()
    assert restored["citation_status"] == "invalid_citations"
    turns = [m["turn"] for m in restored["messages"] if m["role"] == "assistant"]
    assert turns == [first["turn"], second["turn"], wrong["turn"]]
    assert client.get(endpoint, params={"turn": turns[0]}).json()["text"] == "Method A"
    assert client.get(endpoint, params={"turn": turns[1]}).json()["text"] == "42.5"
    assert client.get(endpoint, params={"turn": turns[2]}).status_code == 404
    saved = tmp_path / "sessions" / (path.split("/")[-1] + ".json")
    original = saved.read_bytes()
    data = json.loads(original)
    data["citation_turns"][0]["sources"][identifier]["text"] = "altered"
    saved.write_text(json.dumps(data))
    assert client.get(endpoint, params={"turn": turns[0]}).status_code == 409
    saved.write_bytes(original)
    pdf.write_bytes(b"changed")
    assert client.get(endpoint, params={"turn": turns[0]}).status_code == 409
