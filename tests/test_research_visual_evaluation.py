"""Image-review provenance and label isolation, not model perception accuracy."""

import base64
import copy
import json
from pathlib import Path

import pytest

from corecoder.llm import LLMResponse
from corecoder.rag.evaluation import fingerprint
from examples.research import evaluate_visual_tasks as visual
from tests.test_research import FakeKB, ScriptedLLM, answer, call, chunk

IDENTIFIER = "fig_" + "a" * 24


@pytest.fixture
def case(tmp_path):
    pdf, png = tmp_path / "paper.pdf", tmp_path / "crop.png"
    pdf.write_bytes(b"Unit fixture for hash validation, not a real source PDF")
    png.write_bytes(
        base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Wl6eV8AAAAASUVORK5CYII=")
    )
    row = {
        "chunk_id": IDENTIFIER,
        "visual_id": IDENTIFIER,
        "doc_id": "p1",
        "source": str(pdf),
        "source_version": "v1",
        "pdf_sha256": visual.file_hash(pdf),
        "page": 1,
        "bbox": [0, 0, 40, 40],
        "kind": "visual",
        "image": str(png),
        "image_sha256": visual.file_hash(png),
        "element_type": "table",
        "title": "Paper",
        "section": "PDF page 1",
        "coordinate_system": "PDF points; top-left origin",
        "source_label": "Table 1",
    }

    class KB(FakeKB):
        def list_documents(self):
            return [{"doc_id": "p1", "source": str(pdf), "source_version": "v1", "title": "Paper"}]

    class Store:
        def __init__(self):
            self.path = tmp_path
            self.records = {IDENTIFIER: row}

        def source(self, identifier, kb, doc_id=None):
            return copy.deepcopy(self.records[identifier])

        def search(self, query, kb, doc_id=None, top_k=5):
            return [{"visual_id": IDENTIFIER, "doc_id": "p1", "snippet": "Table 1", "read_required": True}]

        def validate(self, evidence, kb, doc_id=None):
            return evidence.get("observation_verified") is False and all(
                evidence.get(k) == row.get(k) for k in visual.SOURCE_FIELDS
            )

    (tmp_path / "catalog.json").write_text(json.dumps({"source_only": True, "records": [row]}))
    task = {
        "task_id": "image-task",
        "split": "dev",
        "requires_visual": True,
        "component_score_eligible": True,
        "doc_ids": ["p1"],
        "question": "Read the visible table value.",
        "turns": [{"role": "user", "content": "Read the visible table value."}],
        "expected_points": ["GOLD_SECRET_NOT_FOR_MODEL"],
        "reference_answers": ["ORACLE_SECRET"],
        "gold_visual_evidence": [{k: row[k] for k in ("doc_id", "pdf_sha256", "page", "bbox", "image", "image_sha256")}],
    }
    return task, KB([chunk()]), Store(), row


def review_for(packet):
    return {
        "task_id": packet["task_id"],
        "packet_sha256": packet["packet_sha256"],
        "reviewer_type": "llm",
        "reviewer": "fixture-only",
        "human_reviewed": False,
        "points": [True],
        "constraints_met": True,
        "claims": [
            {
                "answer_quote": "7",
                "verdict": "supported",
                "reason": "Fixture provenance check only",
                "support": [
                    {
                        "visual_id": IDENTIFIER,
                        "image_sha256": packet["source_images"][0]["image_sha256"],
                        "reason": "Fixture source",
                    }
                ],
            }
        ],
        "supported_visual_citations": [{"visual_id": IDENTIFIER, "reason": "Fixture source, no perception claim"}],
    }


def packet_for(case):
    task, kb, store, row = case
    result = {
        "status": "ok",
        "answer": "Value **7** [[" + IDENTIFIER + "]]",
        "citations": [{**row, "text": "UNTRUSTED_VISION_INTERPRETATION"}],
        "trace": [
            {"event": "tool_end", "tool": "search_figures", "visual_result_ids": [IDENTIFIER]},
            {"event": "tool_end", "tool": "read_figure", "result_ids": [IDENTIFIER]},
        ],
        "usage": {},
    }
    runner = type("Runner", (), {"evidence": {IDENTIFIER: {**row, "text": "UNTRUSTED_VISION_INTERPRETATION"}}})()
    return visual.packet_for(task, result, runner, store, kb)


def test_visual_task_selection_rejects_renamed_holdout_and_reference_history(case):
    task, *_ = case
    assert visual.visual_tasks([task]) == [task]
    with pytest.raises(ValueError, match="development tasks only"):
        visual.visual_tasks([{**task, "split": "holdout"}])
    contaminated = copy.deepcopy(task)
    contaminated["turns"].insert(0, {"role": "assistant", "content": "GOLD"})
    with pytest.raises(ValueError, match="original single-turn"):
        visual.visual_tasks([contaminated])


def test_source_coverage_requires_correct_paper_pdf_page_and_complete_region(case):
    task, _, store, row = case
    target = task["gold_visual_evidence"][0]
    assert visual.covers(row, {**target, "bbox": [10, 10, 20, 20]})
    assert not visual.covers({**row, "page": 2}, target)
    assert not visual.covers({**row, "pdf_sha256": "changed"}, target)
    assert not visual.covers({**row, "doc_id": "other"}, target)
    assert not visual.covers({**row, "bbox": [0, 0, 20, 20]}, target)
    assert visual.source_recall(task, ["unknown"], store) == 0


def test_review_packet_excludes_vision_observations_and_missing_review_is_not_success(case):
    packet = packet_for(case)
    assert "UNTRUSTED_VISION_INTERPRETATION" not in json.dumps(packet)
    report = visual.score_packets([packet], [])
    assert report["metrics"]["visual_source_read_recall"]["mean"] == 1
    assert report["metrics"]["task_success"]["mean"] is None and not report["complete_review"]
    reviewed = visual.score_packets([packet], [review_for(packet)])
    assert reviewed["metrics"]["task_success"]["mean"] == 1
    fake = review_for(packet)
    fake["claims"][0]["support"][0]["visual_id"] = "unread-image"
    with pytest.raises(ValueError, match="actually read original image"):
        visual.score_packets([packet], [fake])


def test_stale_image_changed_packet_and_false_human_tag_are_rejected(case):
    packet = packet_for(case)
    fake = review_for(packet)
    fake["human_reviewed"] = True
    with pytest.raises(ValueError, match="cannot be labeled human"):
        visual.score_packets([packet], [fake])
    altered = {**packet, "answer": "Different answer"}
    with pytest.raises(ValueError, match="changed after export"):
        visual.score_packets([altered], [])
    Path(packet["source_images"][0]["image"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="original image/PDF changed"):
        visual.score_packets([packet], [review_for(packet)])


def test_empty_answer_is_failure_not_vacuously_faithful_and_duplicates_rejected(case):
    packet = packet_for(case)
    packet.update(answer="", status="error")
    packet["packet_sha256"] = fingerprint({k: v for k, v in packet.items() if k != "packet_sha256"})
    report = visual.score_packets([packet], [])
    assert report["metrics"]["task_success"]["mean"] == 0
    assert report["metrics"]["faithfulness"]["mean"] is None
    with pytest.raises(ValueError, match="Duplicate visual prediction"):
        visual.score_packets([packet, packet], [])


def test_generation_uses_real_tool_protocol_without_labels_and_resumes_without_repeat(case, tmp_path):
    task, kb, store, _ = case
    main = ScriptedLLM(
        [
            call("search_figures", {"query": "Table 1"}),
            call("read_figure", {"visual_id": IDENTIFIER, "question": "Read the visible value."}, "read"),
            answer("Value 7 [[" + IDENTIFIER + "]]"),
        ]
    )
    vision = ScriptedLLM(
        [
            LLMResponse(
                content=json.dumps({"answer": "UNTRUSTED_VISION_INTERPRETATION value 7", "uncertainties": []}),
                prompt_tokens=10,
                completion_tokens=10,
            )
        ]
    )
    config = {
        "features": {"query_rewrite": False, "memory_enabled": False, "citation_repair": False},
        "limits_per_turn": {
            "max_calls": 6,
            "max_tool_calls": 8,
            "max_rounds": 5,
            "max_seconds": 10,
            "max_total_tokens": 50000,
            "max_output_tokens": 256,
            "top_k": 5,
        },
    }
    directory = tmp_path / "run"
    packets = visual.run_tasks([task], config, kb, store, lambda: main, lambda: vision, directory, pause=0)
    assert packets[0]["status"] == "ok" and packets[0]["visual_source_read_recall"] == 1
    assert packets[0]["usage"]["model_calls"] == 4
    requests = json.dumps([call["messages"] for model in [main, vision] for call in model.calls])
    assert "GOLD_SECRET" not in requests and "ORACLE_SECRET" not in requests
    assert "UNTRUSTED_VISION_INTERPRETATION" not in json.dumps(packets)
    visual.run_tasks([task], config, kb, store, lambda: pytest.fail("do not repeat"), lambda: None, directory, pause=0)
