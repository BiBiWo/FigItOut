import hashlib
import json
from types import SimpleNamespace

import pytest

from corecoder.rag.documents import documents_from_qasper, load_documents
from corecoder.rag.evaluation import load_jsonl
from examples.research.build_article_dataset import build_dataset, grouped_split, normalized_text, text_blocks


def test_native_normalization_and_lossless_source_blocks():
    assert normalized_text("ﬁne-\ngrained\n text") == "finegrained text"
    text = "An exact source sentence. " * 100
    blocks = text_blocks(text, 150)
    assert "".join(blocks) == text
    assert all(len(x) <= 150 for x in blocks)
    with pytest.raises(ValueError):
        text_blocks(text, 0)


def test_explicit_pdf_source_and_page_preserve_provenance():
    paper = {
        "title": "Paper",
        "source_url": "/papers/source.pdf",
        "full_text": [{"section_name": "Page 2", "page": 2, "paragraphs": ["Actual native text."]}],
    }
    doc = documents_from_qasper({"local": paper})[0]
    assert doc.source == "/papers/source.pdf" and doc.paragraphs[0].page == 2
    paper["source_url"] = None
    with pytest.raises(ValueError, match="source location"):
        documents_from_qasper({"local": paper})
    paper["source_url"] = "/papers/source.pdf"
    paper["full_text"][0]["page"] = True
    with pytest.raises(ValueError, match="source page"):
        documents_from_qasper({"local": paper})


def _task(key, paragraph, *, probe=False, related=(), task_type="single_paper"):
    return {
        "task_id": key,
        "question": key,
        "turns": [{"role": "user", "content": key}],
        "task_type": task_type,
        "gold_evidence": [{"doc_id": "paper", "paragraph_id": paragraph}],
        "related_task_ids": list(related),
        "prior_model_probe": probe,
    }


def test_split_keeps_shared_evidence_and_probe_exposure_in_development():
    tasks = [
        _task("probe", "p1", probe=True),
        _task("paraphrase", "p1"),
        _task("parent", "p2"),
        _task("child", "p3", related=["parent"]),
    ]
    grouped_split(tasks, 2)
    assert [t["split"] for t in tasks] == ["dev", "dev", "holdout", "holdout"]
    assert tasks[2]["leakage_group"] == tasks[3]["leakage_group"]
    with pytest.raises(ValueError, match="preserve"):
        grouped_split(tasks, 1)


def test_identical_followups_with_different_histories_do_not_force_one_group():
    a, b = _task("a", "p1"), _task("b", "p2")
    for t in [a, b]:
        t["question"] = "What about that?"
        t["turns"] += [{"role": "user", "content": t["question"]}]
    grouped_split([a, b], 1)
    assert a["split"] != b["split"]


def test_builder_pins_sources_separates_labels_and_refuses_frozen_overwrite(tmp_path, monkeypatch):
    import pypdf

    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"fixture")
    pages = [
        SimpleNamespace(extract_text=lambda: "The method uses explicit evidence."),
        SimpleNamespace(extract_text=lambda: "An independent second page."),
    ]
    monkeypatch.setattr(pypdf, "PdfReader", lambda path: SimpleNamespace(pages=pages))
    positive = {
        "task_id": "one",
        "task_type": "single_paper",
        "doc_ids": ["p"],
        "question": "What does it use?",
        "expected_points": ["Explicit evidence."],
        "reference_answers": ["Label-only reference."],
        "unanswerable": False,
        "sources": [{"doc_id": "p", "page": 1, "start": "The method", "end": "explicit evidence."}],
    }
    negative = {
        "task_id": "two",
        "task_type": "insufficient_evidence",
        "doc_ids": ["p"],
        "question": "What is not reported?",
        "expected_points": ["Not reported."],
        "reference_answers": ["Not reported."],
        "unanswerable": True,
        "sources": [],
    }
    source = {
        "papers": [{"id": "p", "file": "paper.pdf", "title": "Paper", "sha256": hashlib.sha256(pdf.read_bytes()).hexdigest()}],
        "tasks": [positive, negative],
    }
    annotations = tmp_path / "annotations.json"
    annotations.write_text(json.dumps(source))
    output = tmp_path / "dataset"
    manifest = build_dataset(tmp_path, output, annotations, 1)
    assert manifest["papers"] == 1 and manifest["pages"] == 2 and manifest["tasks"] == 2
    assert manifest["api_calls"] == 0 and manifest["holdout_predictions_run"] is False
    assert "Label-only reference" not in (output / "corpus/papers.json").read_text()
    docs = load_documents(output / "corpus/papers.json")
    assert docs[0].source == str(pdf.resolve())
    assert [p.page for p in docs[0].paragraphs] == [1, 2]
    tasks = load_jsonl(output / "eval/dev.jsonl") + load_jsonl(output / "eval/holdout.jsonl")
    task = next(t for t in tasks if t["task_id"] == "one")
    assert task["gold_spans"][0]["text"] == "The method uses explicit evidence."
    assert task["gold_evidence"][0]["text"] == docs[0].paragraphs[0].text
    with pytest.raises(ValueError, match="not overwritten"):
        build_dataset(tmp_path, output, annotations, 1)
    pdf.write_bytes(b"changed")
    with pytest.raises(ValueError, match="PDF changed"):
        build_dataset(tmp_path, tmp_path / "changed", annotations, 1)
