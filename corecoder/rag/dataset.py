"""Prepare a reproducible QASPER engineering fixture, separate from the user's domain corpus.

Only public train/dev splits are used. QA labels stay under eval/, never corpus/.
Custom tasks are drafts requiring human review, not automatically verified ground truth.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import tarfile
import urllib.request
from collections import Counter
from pathlib import Path

from .documents import Document, documents_from_qasper

QASPER_URL = "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz"
SOURCE_DESCRIPTION = "https://huggingface.co/datasets/allenai/qasper/blob/main/qasper.py"
MAX_ARCHIVE_BYTES = 128 * 1024 * 1024


def _normalize(text: str) -> str:
    return " ".join(text.split()).casefold()


def _write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _download(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    try:
        with urllib.request.urlopen(QASPER_URL, timeout=60) as response, temporary.open("wb") as stream:
            total = 0
            while block := response.read(1024 * 1024):
                total += len(block)
                if total > MAX_ARCHIVE_BYTES:
                    raise ValueError("QASPER archive exceeds size limit")
                stream.write(block)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_split(archive: Path, split: str) -> dict:
    # Read one member directly: never extract arbitrary archive paths or symlinks.
    with tarfile.open(archive, "r:gz") as tar:
        member = tar.getmember(f"qasper-{split}-v0.3.json")
        if not member.isfile() or member.size > MAX_ARCHIVE_BYTES:
            raise ValueError("Invalid QASPER member")
        with tar.extractfile(member) as stream:
            value = json.load(stream)
    if not isinstance(value, dict):
        raise TypeError("QASPER split must be a paper mapping")
    return value


def _select_documents(data: dict, count: int, exclusions: Counter) -> tuple[dict, list[Document]]:
    selected, documents = {}, []
    for paper_id, paper in sorted(data.items()):
        try:
            doc = documents_from_qasper({paper_id: paper})[0]
        except (ValueError, TypeError):
            exclusions["invalid_or_empty_paper"] += 1
            continue
        # The corpus payload is deliberately whitelisted; no answers/evidence leak.
        selected[paper_id] = {key: paper.get(key, "") for key in ("title", "abstract", "full_text")}
        documents.append(doc)
        if len(documents) == count:
            break
    if len(documents) < count:
        raise ValueError(f"Only {len(documents)} valid papers, requested {count}")
    return selected, documents


def _public_task(doc: Document, qa: dict, split: str, exclusions: Counter) -> dict | None:
    question = qa.get("question", "").strip()
    if not question:
        exclusions["empty_question"] += 1
        return None
    for annotation in qa.get("answers", []):
        answer = annotation.get("answer", {})
        unanswerable = bool(answer.get("unanswerable"))
        evidence = answer.get("evidence") or []
        if any("FLOAT SELECTED" in item for item in evidence):
            exclusions["figure_or_table_annotation"] += 1
            continue
        mapped = []
        for item in evidence:
            normalized = _normalize(item)
            if not normalized:
                continue
            matches = [p for p in doc.paragraphs if normalized in _normalize(p.text)]
            if not matches:
                break
            mapped.extend({"doc_id": doc.doc_id, "paragraph_id": p.paragraph_id, "text": p.text} for p in matches)
        else:
            if not unanswerable and not mapped:
                exclusions["missing_text_evidence"] += 1
                continue
            if unanswerable:
                answer_text, answer_type = "Insufficient evidence in this paper.", "unanswerable"
                mapped = []
            elif answer.get("yes_no") is not None:
                answer_text, answer_type = ("Yes" if answer["yes_no"] else "No"), "boolean"
            elif answer.get("extractive_spans"):
                answer_text, answer_type = "; ".join(answer["extractive_spans"]), "extractive"
            else:
                answer_text, answer_type = (answer.get("free_form_answer") or "").strip(), "abstractive"
            if not answer_text:
                exclusions["empty_answer"] += 1
                continue
            unique = {(p["doc_id"], p["paragraph_id"]): p for p in mapped}
            return {
                "task_id": f"qasper:{qa['question_id']}",
                "split": split,
                "source_split": "train" if split == "dev" else "dev",
                "dataset_role": "engineering_fixture",
                "origin": "qasper_public_annotation",
                "task_type": "single_document",
                "doc_ids": [doc.doc_id],
                "question": question,
                "turns": [{"role": "user", "content": question}],
                "reference_answers": [answer_text],
                "expected_points": [answer_text],
                "answer_type": answer_type,
                "unanswerable": unanswerable,
                "gold_evidence": list(unique.values()),
                "gold_paragraph_ids": sorted({p["paragraph_id"] for p in unique.values()}),
                "annotation_id": annotation.get("annotation_id"),
                "review": {"evidence_mapping_verified": True, "human_reviewed": False},
            }
        exclusions["unmapped_evidence_annotation"] += 1
    exclusions["no_usable_annotation"] += 1
    return None


def _select_tasks(
    data: dict, documents: list[Document], count: int, split: str, exclusions: Counter, seen_questions: set[str]
) -> list[dict]:
    per_document = []
    for doc in documents:
        tasks = []
        for qa in sorted(data[doc.doc_id].get("qas", []), key=lambda q: str(q.get("question_id", ""))):
            task = _public_task(doc, qa, split, exclusions)
            if task:
                tasks.append(task)
        per_document.append(tasks)
    selected = []
    # Round-robin prevents one heavily annotated paper dominating the fixture.
    for index in range(max((len(group) for group in per_document), default=0)):
        for group in per_document:
            if index >= len(group):
                continue
            task = group[index]
            normalized = _normalize(task["question"])
            if normalized in seen_questions:
                exclusions["duplicate_question"] += 1
                continue
            seen_questions.add(normalized)
            selected.append(task)
            if len(selected) == count:
                return selected
    raise ValueError(f"Only {len(selected)} eligible {split} questions; requested {count}")


def _custom_tasks(documents: list[Document], public: list[dict], split: str) -> list[dict]:
    tasks = []
    answerable = [item for item in public if not item["unanswerable"]]
    for index, base in enumerate(answerable[:2]):
        doc = next(d for d in documents if d.doc_id == base["doc_ids"][0])
        task = {
            **base,
            "task_id": f"custom:{split}:followup:{index}",
            "origin": "constructed_draft",
            "task_type": "multi_turn",
            "review": {"evidence_mapping_verified": True, "human_reviewed": False},
        }
        task["turns"] = [
            {"role": "user", "content": f'For our next question, focus on the paper "{doc.title}".'},
            {"role": "assistant", "content": f'I will use "{doc.title}" as the current paper.'},
            {"role": "user", "content": "For that paper: " + base["question"]},
        ]
        task["question"] = task["turns"][-1]["content"]
        task["derived_from"] = base["task_id"]
        tasks.append(task)
    for index in range(2):
        pair = documents[index * 2 : index * 2 + 2]
        if len(pair) != 2:
            break
        evidence = []
        for doc in pair:
            paragraph = next((p for p in doc.paragraphs if p.paragraph_id == "abstract"), doc.paragraphs[0])
            evidence.append({"doc_id": doc.doc_id, "paragraph_id": paragraph.paragraph_id, "text": paragraph.text})
        question = (
            f'Compare the research objectives of "{pair[0].title}" and "{pair[1].title}". Attribute each objective to its paper.'
        )
        tasks.append(
            {
                "task_id": f"custom:{split}:comparison:{index}",
                "split": split,
                "source_split": "train" if split == "dev" else "dev",
                "dataset_role": "engineering_fixture",
                "origin": "constructed_draft",
                "task_type": "cross_document",
                "doc_ids": [d.doc_id for d in pair],
                "question": question,
                "turns": [{"role": "user", "content": question}],
                "reference_answers": [],
                "expected_points": [f"{d.title}: {p['text']}" for d, p in zip(pair, evidence)],
                "answer_type": "comparison",
                "unanswerable": False,
                "gold_evidence": evidence,
                "gold_paragraph_ids": [p["paragraph_id"] for p in evidence],
                "review": {"evidence_mapping_verified": True, "human_reviewed": False},
            }
        )
    doc = documents[-1]
    question = (
        f'According only to "{doc.title}", what was the exact total electricity consumption of its experiments in kilowatt-hours?'
    )
    tasks.append(
        {
            "task_id": f"custom:{split}:insufficient",
            "split": split,
            "source_split": "train" if split == "dev" else "dev",
            "dataset_role": "engineering_fixture",
            "origin": "constructed_draft",
            "task_type": "insufficient_evidence",
            "doc_ids": [doc.doc_id],
            "question": question,
            "turns": [{"role": "user", "content": question}],
            "reference_answers": [],
            "expected_points": ["State that the supplied paper does not establish the requested quantity."],
            "answer_type": "unanswerable",
            "unanswerable": True,
            "gold_evidence": [],
            "gold_paragraph_ids": [],
            "review": {
                "evidence_mapping_verified": False,
                "human_reviewed": False,
                "note": "Draft negative: reviewer must check the entire paper before using as scored ground truth.",
            },
        }
    )
    return tasks


def _apply_review(
    tasks: list[dict], documents: list[Document], path: Path, archive_sha256: str, corpus_sha256: str
) -> tuple[list[dict], dict]:
    """Replay source-pinned label corrections; this never evaluates model predictions."""
    review = json.loads(path.read_text(encoding="utf-8"))
    if review.get("reviewer_type") != "assistant" or review.get("human_reviewed") is not False:
        raise ValueError("This review must explicitly identify an assistant, not a human reviewer")
    if review.get("archive_sha256") != archive_sha256 or review.get("corpus_sha256") != corpus_sha256:
        raise ValueError("Review source hashes do not match the prepared corpus/archive")
    records = review["tasks"]
    task_ids = {task["task_id"] for task in tasks}
    if len(records) != len(task_ids) or {record["task_id"] for record in records} != task_ids:
        raise ValueError("Review task IDs must exactly cover the prepared fixture")
    reviewed = copy.deepcopy(tasks)
    by_id = {task["task_id"]: task for task in reviewed}
    docs = {doc.doc_id: doc for doc in documents}
    allowed = {
        "question",
        "turns",
        "reference_answers",
        "expected_points",
        "answer_type",
        "unanswerable",
        "gold_evidence",
        "gold_paragraph_ids",
    }
    for record in records:
        task = by_id[record["task_id"]]
        digest = hashlib.sha256(json.dumps(task, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        if digest != record["original_task_sha256"]:
            raise ValueError(f"Original task changed: {task['task_id']}")
        versions = {doc_id: docs[doc_id].source_version for doc_id in task["doc_ids"]}
        if versions != record["source_versions"]:
            raise ValueError(f"Review document versions changed: {task['task_id']}")
        for change in record["changes"]:
            field = change["field"]
            if field not in allowed or task.get(field) != change["old"]:
                raise ValueError(f"Invalid review change or old value: {task['task_id']} / {field}")
            task[field] = change["new"]
        for evidence in task["gold_evidence"]:
            doc_id = evidence["doc_id"]
            if doc_id not in task["doc_ids"] or not any(
                p.paragraph_id == evidence["paragraph_id"] and p.text == evidence["text"] for p in docs[doc_id].paragraphs
            ):
                raise ValueError(f"Review evidence is not source text: {task['task_id']}")
        if task["turns"][-1]["content"] != task["question"]:
            raise ValueError(f"Review question and final turn disagree: {task['task_id']}")
        task["score_eligible"] = record["score_eligible"]
        task["evaluation_track"] = record["evaluation_track"]
        task["review"].update(
            {
                "reviewer_type": "assistant",
                "human_reviewed": False,
                "semantic_review_status": record["review_status"],
                "reason": record["reason"],
                "source": str(path),
            }
        )
        if task["task_type"] == "insufficient_evidence":
            task["review"]["note"] = (
                "Assistant checked the supplied extracted text; original PDF and human review remain unverified."
            )
    return reviewed, review


def prepare_qasper(
    output_dir: Path = Path("data"),
    papers: int = 25,
    questions: int = 10,
    archive_path: Path | None = None,
    include_holdout: bool = False,
    review_overrides: Path | None = None,
) -> dict:
    """Create engineering-only corpus and eval manifests. Full fixture has 40 task drafts.

    With include_holdout=False, questions train-derived public development tasks are
    prepared. With include_holdout=True, fixed 15 train + 10 dev papers are used,
    with 15 public + 5 custom tasks in each evaluation partition.
    """
    output_dir = Path(output_dir)
    if papers < 1 or questions < 1:
        raise ValueError("papers and questions must be positive")
    if include_holdout and papers != 25:
        raise ValueError("The holdout fixture requires exactly 25 papers (15 train + 10 dev)")
    archive = Path(archive_path) if archive_path else output_dir / "raw" / "qasper-train-dev-v0.3.tgz"
    if not archive.exists():
        _download(archive)
    exclusions = Counter()
    train = _read_split(archive, "train")
    corpus, docs = _select_documents(train, 15 if include_holdout else papers, exclusions)
    seen = set()
    dev_tasks = _select_tasks(train, docs, 15 if include_holdout else questions, "dev", exclusions, seen)
    train_ids = [doc.doc_id for doc in docs]
    holdout_tasks, holdout_ids = [], []
    if include_holdout:
        dev_tasks += _custom_tasks(docs, dev_tasks, "dev")
        official_dev = _read_split(archive, "dev")
        holdout_corpus, holdout_docs = _select_documents(official_dev, 10, exclusions)
        if set(corpus) & set(holdout_corpus):
            raise ValueError("Official source splits share selected paper IDs")
        holdout_tasks = _select_tasks(official_dev, holdout_docs, 15, "holdout", exclusions, seen)
        holdout_tasks += _custom_tasks(holdout_docs, holdout_tasks, "holdout")
        holdout_ids = [doc.doc_id for doc in holdout_docs]
        corpus.update(holdout_corpus)
        docs += holdout_docs
    archive_sha256 = hashlib.sha256(archive.read_bytes()).hexdigest()
    corpus_sha256 = hashlib.sha256((json.dumps(corpus, ensure_ascii=False, indent=2) + "\n").encode()).hexdigest()
    review = None
    if review_overrides is not None:
        reviewed, review = _apply_review(dev_tasks + holdout_tasks, docs, Path(review_overrides), archive_sha256, corpus_sha256)
        dev_tasks = [task for task in reviewed if task["split"] == "dev"]
        holdout_tasks = [task for task in reviewed if task["split"] == "holdout"]
    elif (output_dir / "eval" / "review.json").exists():
        raise ValueError("Existing reviewed fixture requires --review-overrides; refusing to discard review")
    corpus_path = output_dir / "corpus" / "qasper_engineering.json"
    _write_json(corpus_path, corpus)
    for name, tasks in [("dev", dev_tasks), ("holdout", holdout_tasks)]:
        if not tasks:
            continue
        path = output_dir / "eval" / f"{name}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(task, ensure_ascii=False) + "\n" for task in tasks), encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "dataset": "QASPER v0.3",
        "dataset_role": "engineering_fixture",
        "not_user_domain_corpus": True,
        "license": "CC BY 4.0",
        "archive_url": QASPER_URL,
        "source_definition": SOURCE_DESCRIPTION,
        "archive_sha256": archive_sha256,
        "corpus_sha256": corpus_sha256,
        "selection_rule": "Sorted paper IDs with readable text; questions round-robin by paper and sorted question_id; no model scores used.",
        "document_count": len(docs),
        "paragraph_count": sum(len(d.paragraphs) for d in docs),
        "development_paper_ids": train_ids,
        "holdout_paper_ids": holdout_ids,
        "development_task_count": len(dev_tasks),
        "holdout_task_count": len(holdout_tasks),
        "public_task_count": sum(t["origin"] == "qasper_public_annotation" for t in dev_tasks + holdout_tasks),
        "custom_draft_count": sum(t["origin"] == "constructed_draft" for t in dev_tasks + holdout_tasks),
        "exclusions": dict(exclusions),
        "qa_labels_in_corpus": False,
        "human_review_complete": False,
        "limitations": [
            "NLP papers are engineering fixtures, not the user's image-segmentation domain corpus.",
            "Only text evidence is mapped; figure/table annotations are excluded.",
            "Custom tasks are drafts; negative tasks require human verification before scoring.",
            "Source splits and exact normalized duplicate questions are separated; near-duplicate semantic review remains required.",
        ],
    }
    if review is not None:
        manifest["annotation_review"] = {
            "source": str(review_overrides),
            "sha256": hashlib.sha256(Path(review_overrides).read_bytes()).hexdigest(),
            "reviewer_type": "assistant",
            "human_reviewed": False,
            "task_count": len(review["tasks"]),
            "status_counts": dict(Counter(item["review_status"] for item in review["tasks"])),
            "score_eligible_count": sum(task["score_eligible"] for task in dev_tasks + holdout_tasks),
        }
        manifest["limitations"][2:] = [
            "Annotations were semantically reviewed by an assistant, not a human; local corrections are not official QASPER benchmark labels.",
            "Cross-split source/answer-content duplicates were not found in assistant review; shared templates and four within-split follow-ups remain correlated.",
            "Unanswerability is scoped to the supplied extracted text, which can omit original PDF sections.",
        ]
        _write_json(output_dir / "eval" / "review.json", review)
    _write_json(output_dir / "qasper_manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--papers", type=int, default=25)
    parser.add_argument("--questions", type=int, default=10)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--include-holdout", action="store_true", help="Prepare 20 development + 20 held-out task drafts")
    parser.add_argument("--review-overrides", type=Path, help="Replay source-pinned assistant annotation review")
    args = parser.parse_args()
    print(
        json.dumps(
            prepare_qasper(args.output, args.papers, args.questions, args.archive, args.include_holdout, args.review_overrides),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
