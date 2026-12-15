import hashlib
import io
import json
import tarfile

import pytest

from corecoder.rag.dataset import prepare_qasper
from corecoder.rag.documents import chunk_documents, load_documents


def _paper(paper_id):
    paragraph = f"The method of {paper_id} uses structured retrieval with lexical and dense search."
    return {
        "title": f"Study {paper_id}",
        "abstract": f"Research objective of {paper_id} is evidence retrieval.",
        "full_text": [{"section_name": "Method", "paragraphs": [paragraph]}],
        "qas": [
            {
                "question_id": f"{paper_id}-q1",
                "question": f"Which method is used in {paper_id}?",
                "answers": [
                    {
                        "annotation_id": "ann1",
                        "answer": {"unanswerable": False, "extractive_spans": ["structured retrieval"], "evidence": [paragraph]},
                    }
                ],
            },
            {
                "question_id": f"{paper_id}-q2",
                "question": f"Which searches does {paper_id} combine?",
                "answers": [
                    {
                        "annotation_id": "ann2",
                        "answer": {
                            "unanswerable": False,
                            "free_form_answer": "Lexical and dense search.",
                            "evidence": [paragraph],
                        },
                    }
                ],
            },
        ],
    }


def _archive(tmp_path, train_count=15, dev_count=10):
    archive = tmp_path / "fixture.tgz"
    with tarfile.open(archive, "w:gz") as tf:
        for split, prefix, count in [("train", "train", train_count), ("dev", "held", dev_count)]:
            content = json.dumps({f"{prefix}{i:02}": _paper(f"{prefix}{i:02}") for i in range(count)}).encode()
            info = tarfile.TarInfo(f"qasper-{split}-v0.3.json")
            info.size = len(content)
            tf.addfile(info, io.BytesIO(content))
    return archive


def test_preparation_excludes_labels_and_maps_real_evidence(tmp_path):
    archive = _archive(tmp_path)
    output = tmp_path / "data"
    manifest = prepare_qasper(output, papers=3, questions=3, archive_path=archive)
    assert manifest["dataset_role"] == "engineering_fixture"
    assert manifest["not_user_domain_corpus"] is True
    assert manifest["document_count"] == 3
    assert manifest["holdout_task_count"] == 0
    corpus_path = output / "corpus" / "qasper_engineering.json"
    corpus = json.loads(corpus_path.read_text())
    assert all(set(paper) == {"title", "abstract", "full_text"} for paper in corpus.values())
    documents = load_documents(corpus_path)
    chunks = chunk_documents(documents)
    tasks = [json.loads(line) for line in (output / "eval" / "dev.jsonl").read_text().splitlines()]
    for task in tasks:
        for evidence in task["gold_evidence"]:
            assert any(c.doc_id == evidence["doc_id"] and evidence["paragraph_id"] in c.paragraph_ids for c in chunks)
        assert task["review"]["human_reviewed"] is False
    assert not (output / "eval" / "holdout.jsonl").exists()
    assert prepare_qasper(output, 3, 3, archive) == manifest


def test_full_engineering_fixture_keeps_paper_and_task_groups_separate(tmp_path):
    output = tmp_path / "data"
    manifest = prepare_qasper(output, archive_path=_archive(tmp_path), include_holdout=True)
    assert manifest["document_count"] == 25
    assert manifest["development_task_count"] == manifest["holdout_task_count"] == 20
    assert manifest["public_task_count"] == 30
    assert manifest["custom_draft_count"] == 10
    assert not set(manifest["development_paper_ids"]) & set(manifest["holdout_paper_ids"])
    groups = {}
    for split in ["dev", "holdout"]:
        groups[split] = [json.loads(line) for line in (output / "eval" / f"{split}.jsonl").read_text().splitlines()]
        expected_source = "train" if split == "dev" else "dev"
        assert all(task["source_split"] == expected_source for task in groups[split])
        assert all(not task["review"]["human_reviewed"] for task in groups[split])
        assert sum(task["task_type"] == "multi_turn" for task in groups[split]) == 2
    assert not {task["question"] for task in groups["dev"]} & {task["question"] for task in groups["holdout"]}


def test_invalid_requests_and_insufficient_annotations_fail(tmp_path):
    archive = _archive(tmp_path, train_count=1)
    with pytest.raises(ValueError, match="positive"):
        prepare_qasper(tmp_path / "data", papers=0, archive_path=archive)
    with pytest.raises(ValueError, match="Only 1 valid"):
        prepare_qasper(tmp_path / "data", papers=2, archive_path=archive)
    with pytest.raises(ValueError, match="eligible"):
        prepare_qasper(tmp_path / "data", papers=1, questions=9, archive_path=archive)


def test_unmapped_or_table_evidence_is_not_silently_scored(tmp_path):
    data = {"x": _paper("x")}
    data["x"]["qas"][0]["answers"][0]["answer"]["evidence"] = ["FLOAT SELECTED: figure 1"]
    data["x"]["qas"][1]["answers"][0]["answer"]["evidence"] = ["Not found in the document"]
    archive = tmp_path / "bad.tgz"
    with tarfile.open(archive, "w:gz") as tf:
        body = json.dumps(data).encode()
        info = tarfile.TarInfo("qasper-train-v0.3.json")
        info.size = len(body)
        tf.addfile(info, io.BytesIO(body))
    with pytest.raises(ValueError, match="eligible"):
        prepare_qasper(tmp_path / "data", papers=1, questions=1, archive_path=archive)


def _review_fixture(tmp_path):
    archive = _archive(tmp_path)
    output = tmp_path / "data"
    manifest = prepare_qasper(output, 3, 3, archive)
    tasks = [json.loads(line) for line in (output / "eval/dev.jsonl").read_text().splitlines()]
    docs = {doc.doc_id: doc for doc in load_documents(output / "corpus/qasper_engineering.json")}
    records = []
    for task in tasks:
        records.append(
            {
                "task_id": task["task_id"],
                "original_task_sha256": hashlib.sha256(json.dumps(task, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
                "source_versions": {doc_id: docs[doc_id].source_version for doc_id in task["doc_ids"]},
                "changes": [],
                "score_eligible": True,
                "evaluation_track": "public_annotation_unchanged",
                "review_status": "accepted",
                "reason": "Fixture review; no human verification claimed.",
            }
        )
    records[0]["changes"] = [
        {
            "field": "expected_points",
            "old": tasks[0]["expected_points"],
            "new": ["The method combines lexical and dense retrieval."],
        }
    ]
    records[0]["review_status"] = "corrected"
    records[0]["evaluation_track"] = "local_reviewed_variant"
    records[1].update(score_eligible=False, review_status="excluded_ambiguous")
    review = {
        "reviewer_type": "assistant",
        "human_reviewed": False,
        "archive_sha256": manifest["archive_sha256"],
        "corpus_sha256": manifest["corpus_sha256"],
        "tasks": records,
    }
    path = tmp_path / "review.json"
    path.write_text(json.dumps(review))
    return output, archive, path, review, tasks


def test_assistant_review_replays_and_preserves_source_labels_and_corpus(tmp_path):
    output, archive, path, _, original_tasks = _review_fixture(tmp_path)
    original_corpus = (output / "corpus/qasper_engineering.json").read_bytes()
    result = prepare_qasper(output, 3, 3, archive, review_overrides=path)
    tasks = [json.loads(line) for line in (output / "eval/dev.jsonl").read_text().splitlines()]
    assert tasks[0]["expected_points"] == ["The method combines lexical and dense retrieval."]
    assert tasks[0]["reference_answers"] == original_tasks[0]["reference_answers"]
    assert tasks[1]["score_eligible"] is False
    assert all(t["review"]["reviewer_type"] == "assistant" and not t["review"]["human_reviewed"] for t in tasks)
    assert result["annotation_review"]["score_eligible_count"] == 2
    assert (output / "corpus/qasper_engineering.json").read_bytes() == original_corpus
    before = (output / "eval/dev.jsonl").read_bytes()
    assert prepare_qasper(output, 3, 3, archive, review_overrides=path) == result
    assert (output / "eval/dev.jsonl").read_bytes() == before
    with pytest.raises(ValueError, match="refusing to discard"):
        prepare_qasper(output, 3, 3, archive)
    assert (output / "eval/dev.jsonl").read_bytes() == before


@pytest.mark.parametrize(
    "failure",
    ["human", "source_hash", "task_hash", "document_version", "old_value", "unknown_field", "task_ids", "evidence", "turns"],
)
def test_review_rejects_drift_or_fabricated_evidence_before_overwriting(tmp_path, failure):
    output, archive, path, review, tasks = _review_fixture(tmp_path)
    record = review["tasks"][0]
    if failure == "human":
        review["human_reviewed"] = True
    elif failure == "source_hash":
        review["archive_sha256"] = "changed"
    elif failure == "task_hash":
        record["original_task_sha256"] = "changed"
    elif failure == "document_version":
        record["source_versions"] = {}
    elif failure == "old_value":
        record["changes"][0]["old"] = ["changed"]
    elif failure == "unknown_field":
        record["changes"] = [{"field": "doc_ids", "old": tasks[0]["doc_ids"], "new": ["wrong-paper"]}]
    elif failure == "task_ids":
        review["tasks"].pop()
    elif failure == "evidence":
        evidence = {**tasks[0]["gold_evidence"][0], "text": "Invented support"}
        record["changes"] = [{"field": "gold_evidence", "old": tasks[0]["gold_evidence"], "new": [evidence]}]
    elif failure == "turns":
        record["changes"] = [{"field": "question", "old": tasks[0]["question"], "new": "New wording"}]
    path.write_text(json.dumps(review))
    before = (output / "eval/dev.jsonl").read_bytes()
    with pytest.raises(ValueError):
        prepare_qasper(output, 3, 3, archive, review_overrides=path)
    assert (output / "eval/dev.jsonl").read_bytes() == before
    assert not (output / "eval/review.json").exists()
