import copy
import json
from pathlib import Path

import pytest

from corecoder.rag.documents import Document, Paragraph
from examples.research.build_unified_testset import build, make_text, validate_task_sources


def source_task():
    doc = Document("paper", "Source paper", "/unused.pdf", "version", [Paragraph("s0:p0", "Method", "Exact source fact.", 1)])
    task = make_text(
        {"task_id": "new", "question": "What is the fact?", "points": ["Exact source fact."], "refs": {"paper": ["s0:p0"]}},
        {"paper": doc},
    )
    return doc, task


def test_source_validation_rejects_fabricated_text_scope_and_stale_spans():
    doc, task = source_task()
    validate_task_sources(task, {"paper": doc}, {"paper": "pdf-hash"})
    bad = copy.deepcopy(task)
    bad["gold_evidence"][0]["text"] = "Fabricated fact."
    with pytest.raises(ValueError, match="absent, changed or outside scope"):
        validate_task_sources(bad, {"paper": doc}, {"paper": "pdf-hash"})
    bad = copy.deepcopy(task)
    bad["doc_ids"] = []
    with pytest.raises(ValueError, match="outside scope"):
        validate_task_sources(bad, {"paper": doc}, {"paper": "pdf-hash"})
    bad = copy.deepcopy(task)
    bad["gold_spans"] = [{"doc_id": "paper", "pdf_sha256": "stale", "page": 1, "text": "Exact source fact."}]
    with pytest.raises(ValueError, match="span source differs"):
        validate_task_sources(bad, {"paper": doc}, {"paper": "pdf-hash"})


def test_multiturn_never_injects_reference_assistant_history():
    doc, _ = source_task()
    spec = {
        "task_id": "dialog",
        "kind": "multiturn_text",
        "questions": ["First question?", "Summarize it."],
        "points": ["Exact source fact."],
        "refs": {"paper": ["s0:p0"]},
        "turn_rubrics": [{"expected_points": ["Exact source fact."]}] * 2,
    }
    task = make_text(spec, {"paper": doc})
    validate_task_sources(task, {"paper": doc}, {"paper": "pdf-hash"})
    assert task["turns"] == [{"role": "user", "content": q} for q in spec["questions"]]
    task["turns"].insert(1, {"role": "assistant", "content": "Leaked reference answer"})
    with pytest.raises(ValueError, match="original user turns"):
        validate_task_sources(task, {"paper": doc}, {"paper": "pdf-hash"})


def test_incomplete_draft_does_not_publish_or_mutate_historical_labels(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = Path("data")
    root.mkdir()
    Path("paper.pdf").write_bytes(b"%PDF-test-source")
    corpus = {
        "paper": {
            "title": "Source paper",
            "abstract": "",
            "source_url": str(Path("paper.pdf").resolve()),
            "full_text": [{"section_name": "Method", "page": 1, "paragraphs": ["Exact source fact."]}],
        }
    }
    (root / "papers.json").write_text(json.dumps(corpus))
    (root / "segmentation_eval_v2_plan.json").write_text(
        json.dumps({"core_categories": [{"kind": "single_paper_text", "count": 70}], "core_question_languages": {"en": 70}})
    )
    from corecoder.rag.documents import load_documents

    doc = load_documents(root / "papers.json")[0]
    paths = []
    for split in ["dev", "holdout"]:
        task = make_text(
            {"task_id": split, "question": split + " question?", "points": ["Exact source fact."], "refs": {"paper": ["s0:p0"]}},
            {"paper": doc},
        )
        task["split"] = split
        path = root / "segmentation_v1/eval" / f"{split}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(task) + "\n")
        paths.append((path, path.read_bytes()))
    output = root / "new-suite"
    manifest = build(output, root / "papers.json", [])
    assert manifest["status"] == "in_progress_not_published" and manifest["tasks"] == 2
    assert not (output / "test.jsonl").exists()
    assert {json.loads(line)["split"] for line in (output / "candidates.jsonl").read_text().splitlines()} == {"test"}
    with pytest.raises(ValueError, match="incomplete"):
        build(output, root / "papers.json", [], publish=True)
    assert not (output / "test.jsonl").exists()
    assert all(path.read_bytes() == before for path, before in paths)


def test_visual_gold_renders_source_and_rejects_changed_image(tmp_path):
    from pypdf import PdfWriter

    from examples.research.build_unified_testset import file_hash, make_visual

    source = tmp_path / "source.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    writer.write(source)
    doc = Document("paper", "Source", str(source), "version", [])
    spec = {
        "task_id": "visual",
        "kind": "table",
        "doc_id": "paper",
        "page": 1,
        "bbox": [10, 10, 80, 80],
        "target": "Table 1",
        "question": "Read the table",
        "points": ["A source rubric"],
    }
    task = make_visual(spec, {"paper": doc}, tmp_path / "gold")
    validate_task_sources(task, {"paper": doc}, {"paper": file_hash(source)})
    assert task["requires_visual"] and not task["gold_evidence"]
    Path(task["gold_visual_evidence"][0]["image"]).write_bytes(b"changed-image")
    with pytest.raises(ValueError, match="image changed"):
        validate_task_sources(task, {"paper": doc}, {"paper": file_hash(source)})
    with pytest.raises(ValueError, match="inside the page"):
        make_visual({**spec, "bbox": [0, 0, 110, 100]}, {"paper": doc}, tmp_path / "bad")


def test_component_views_reuse_tasks_without_counting_them_twice(tmp_path):
    from examples.research.build_unified_testset import publish_views

    _doc, task = source_task()
    task.update(core_kind="single_paper_text", split="test")
    boundary = [
        {
            "scenario_id": "boundary",
            "kind": "unresolved_reference",
            "split": "test",
            "expected_behavior": "Clarify scope",
            "human_reviewed": False,
        }
    ]
    (tmp_path / "boundary_annotations.json").write_text(json.dumps(boundary))
    plan = {
        "extra_engineering_boundary": [{"kind": "unresolved_reference", "count": 1}],
        "components": {
            k: {"count": n}
            for k, n in {"end_to_end": 1, "text_retrieval": 1, "visual_retrieval": 0, "boundary": 1, "nlu": 2}.items()
        },
    }
    result = publish_views(tmp_path, [task], plan)
    assert result["unique_scenarios"] == 2
    views = json.loads((tmp_path / "component_views.json").read_text())
    assert views["views"]["nlu"] == ["new", "boundary"]
    assert views["additional_unique_tasks"] == 0
    boundary.append(boundary[0])
    (tmp_path / "boundary_annotations.json").write_text(json.dumps(boundary))
    with pytest.raises(ValueError, match="boundary quotas"):
        publish_views(tmp_path, [task], plan)
