"""Build source-pinned, all-test tasks without changing historical labels or corpus.

Draft output is deliberately named candidates.jsonl. test.jsonl is published only
after all planned quotas and source checks pass; generation never receives labels.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from corecoder.rag.documents import load_documents
from corecoder.rag.evaluation import fingerprint, load_jsonl, write_json, write_jsonl
from corecoder.rag.pdf import render_region
from examples.research.build_article_dataset import grouped_split


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def core_kind(task):
    names = {
        "single_paper": "single_paper_text",
        "cross_document": "cross_paper_text",
        "multi_turn": "multiturn_text",
        "insufficient_evidence": "insufficient_evidence_text",
        "table": "table",
    }
    if task["task_type"] in names:
        return names[task["task_type"]]
    if task["task_id"] in {"seg-v1:figure:mwnet:2", "seg-v1:figure:vivim:2"}:
        return "curve_or_bar_chart"
    if task["task_id"] == "seg-v1:figure:mwnet:3":
        return "qualitative_segmentation_figure"
    if task["task_type"] == "figure":
        return "architecture_diagram"
    raise ValueError("Unknown task category")


def validate_task_sources(task, documents, pdf_hashes):
    """Check actual source bytes/mappings; this does not prove semantic labels."""
    if not task["turns"] or any(t.get("role") != "user" for t in task["turns"]):
        raise ValueError("Only original user turns are permitted")
    if task["turns"][-1]["content"] != task["question"]:
        raise ValueError("Last question differs from conversation")
    if not set(task["doc_ids"]) <= documents.keys():
        raise ValueError("Unknown document scope")
    paragraphs = {(d.doc_id, p.paragraph_id): p for d in documents.values() for p in d.paragraphs}
    for item in task.get("gold_evidence", []):
        key = item["doc_id"], item["paragraph_id"]
        if item["doc_id"] not in task["doc_ids"] or key not in paragraphs or item["text"] != paragraphs[key].text:
            raise ValueError("Evidence paragraph absent, changed or outside scope")
    for item in task.get("gold_spans", []):
        if item["doc_id"] not in task["doc_ids"] or pdf_hashes[item["doc_id"]] != item["pdf_sha256"]:
            raise ValueError("Evidence span source differs")
        if not any(item["text"] in p.text for p in documents[item["doc_id"]].paragraphs):
            # A source span may cross a paragraph boundary; normalize spaces only.
            text = " ".join(p.text for p in documents[item["doc_id"]].paragraphs if p.page == item["page"])
            if " ".join(item["text"].split()) not in " ".join(text.split()):
                raise ValueError("Source span is missing from pinned page")
    for item in task.get("gold_visual_evidence", []):
        if item["doc_id"] not in task["doc_ids"] or pdf_hashes[item["doc_id"]] != item["pdf_sha256"]:
            raise ValueError("Visual source version or scope differs")
        if file_hash(item["image"]) != item["image_sha256"]:
            raise ValueError("Visual source image changed")
        if len(item["bbox"]) != 4 or not item["bbox"][0] < item["bbox"][2] or not item["bbox"][1] < item["bbox"][3]:
            raise ValueError("Invalid visual source rectangle")
    positive = bool(task.get("gold_evidence") or task.get("gold_visual_evidence"))
    if bool(task["unanswerable"]) == positive:
        raise ValueError("Answerability and gold evidence conflict")
    if not task["expected_points"] or not task["reference_answers"]:
        raise ValueError("Missing answer rubric")
    if len(task["turns"]) > 1 and len(task.get("turn_rubrics", [])) != len(task["turns"]):
        raise ValueError("Missing per-turn rubric")


def make_text(spec, documents):
    doc_ids = list(spec["refs"])
    evidence = []
    for did, ids in spec["refs"].items():
        by_id = {p.paragraph_id: p for p in documents[did].paragraphs}
        for pid in ids:
            p = by_id[pid]
            evidence.append({"doc_id": did, "paragraph_id": pid, "text": p.text})
    kind = spec.get("kind", "single_paper_text")
    task_type = {
        "single_paper_text": "single_paper",
        "cross_paper_text": "cross_document",
        "multiturn_text": "multi_turn",
        "insufficient_evidence_text": "insufficient_evidence",
    }[kind]
    questions = spec.get("questions", [spec.get("question")])
    if not all(isinstance(q, str) and q.strip() for q in questions):
        raise ValueError("Empty author question")
    return {
        "task_id": spec["task_id"],
        "task_type": task_type,
        "core_kind": kind,
        "doc_ids": doc_ids,
        "question": questions[-1],
        "turns": [{"role": "user", "content": q} for q in questions],
        "expected_points": spec["points"],
        "reference_answers": [" ".join(spec["points"])],
        "unanswerable": kind == "insufficient_evidence_text",
        "gold_evidence": evidence,
        "gold_paragraph_ids": [e["paragraph_id"] for e in evidence],
        "gold_spans": [],
        "gold_visual_evidence": [],
        "requires_visual": False,
        "score_eligible": True,
        "component_score_eligible": True,
        "answer_type": "comparison" if kind == "cross_paper_text" else "free_form",
        "turn_rubrics": spec.get("turn_rubrics", []),
        "related_task_ids": spec.get("related_task_ids", []),
        "task_rubric": spec.get(
            "task_rubric", "Cover the required points, preserve attribution and cite supporting original evidence."
        ),
        "review": {"reviewer_type": "assistant", "human_reviewed": False, "semantic_review_status": "source_authored"},
        "origin": "assistant_authored_source_grounded",
        "origin_task_id": None,
        "previously_probed": spec.get("previously_probed", False),
        "negative_review": spec.get("negative_review"),
        "subkind": spec.get("subkind"),
    }


def make_visual(spec, documents, output):
    """Render gold regions from pinned source PDFs, separately from runtime search."""
    did = spec["doc_id"]
    # Reuse the text task schema, then replace its modality-specific fields.
    task = make_text({**spec, "kind": "single_paper_text", "refs": {did: []}}, documents)
    key = fingerprint([file_hash(documents[did].source), spec["page"], spec["bbox"]])
    image = output / "assets" / f"{key}.png"
    visual = render_region(documents[did].source, spec["page"], spec["bbox"], image)
    visual.update(doc_id=did, image_sha256=file_hash(image), image=str(image.resolve()))
    task.update(
        core_kind=spec["kind"],
        task_type="table" if spec["kind"] == "table" else "figure",
        requires_visual=True,
        gold_visual_evidence=[visual],
        visual_target=spec["target"],
        visual_checks=spec.get("visual_checks", {}),
        source_caveat=spec.get("source_caveat"),
    )
    return task


def publish_views(output, tasks, plan):
    boundary = json.loads((output / "boundary_annotations.json").read_text())
    counts = Counter(t["kind"] for t in boundary)
    if counts != {r["kind"]: r["count"] for r in plan["extra_engineering_boundary"]}:
        raise ValueError("Incomplete boundary quotas")
    if len({t["scenario_id"] for t in boundary}) != len(boundary):
        raise ValueError("Duplicate boundary scenario")
    for task in boundary:
        if task["split"] != "test" or not task["expected_behavior"] or task.get("human_reviewed") is not False:
            raise ValueError("Invalid boundary annotation")
    core = [{**t, "scenario_id": t["task_id"]} for t in tasks]
    if {t["scenario_id"] for t in core} & {t["scenario_id"] for t in boundary}:
        raise ValueError("Boundary and core IDs overlap")
    views = {
        "end_to_end": [t["task_id"] for t in tasks],
        "text_retrieval": [t["task_id"] for t in tasks if not t["requires_visual"] and not t["unanswerable"]],
        "visual_retrieval": [t["task_id"] for t in tasks if t["requires_visual"]],
        "boundary": [t["task_id"] for t in tasks if t["unanswerable"]] + [t["scenario_id"] for t in boundary],
        "nlu": [
            t["task_id"]
            for kind in ("single_paper_text", "cross_paper_text", "multiturn_text")
            for t in [x for x in tasks if x["core_kind"] == kind][:20]
        ]
        + [t["scenario_id"] for t in boundary if t["kind"] in {"unresolved_reference", "scope_conflict"}],
    }
    if any(len(views[k]) != spec["count"] for k, spec in plan["components"].items()):
        raise ValueError("Component view size differs from plan")
    write_jsonl(output / "boundary.jsonl", boundary)
    write_jsonl(output / "all_test.jsonl", core + boundary)
    write_json(output / "component_views.json", {"split": "test", "views": views, "additional_unique_tasks": 0})
    return {
        "extra_boundary_tasks": len(boundary),
        "unique_scenarios": len(core) + len(boundary),
        "component_counts": {k: len(v) for k, v in views.items()},
    }


def build(output, corpus_path, annotations, publish=False):
    plan = json.loads(Path("data/segmentation_eval_v2_plan.json").read_text())
    documents = {d.doc_id: d for d in load_documents(corpus_path)}
    pdf_hashes = {did: file_hash(doc.source) for did, doc in documents.items()}
    tasks, inherited = [], []
    for split in ("dev", "holdout"):
        for old in load_jsonl(Path(f"data/segmentation_v1/eval/{split}.jsonl")):
            task = copy.deepcopy(old)
            validate_task_sources(task, documents, pdf_hashes)
            task.update(
                core_kind=core_kind(task),
                origin_task_id=old["task_id"],
                previously_probed=True,
                historical_split=split,
                historical_task_sha256=fingerprint(old),
            )
            inherited.append(
                {
                    "task_id": task["task_id"],
                    "source_mapping_verified": True,
                    "inherited_semantic_review": old.get("review"),
                    "human_reviewed": False,
                }
            )
            tasks.append(task)
    for spec in annotations:
        tasks.append(
            make_visual(spec, documents, output) if "visual_sources" == spec.get("modality") else make_text(spec, documents)
        )
    for task in tasks:
        task.update(split="test", dataset_role="unified_segmentation_test", human_reviewed=False)
        task["language"] = "zh" if re.search(r"[\u4e00-\u9fff]", task["question"]) else "en"
        validate_task_sources(task, documents, pdf_hashes)
        task["required_evidence_groups"] = [
            {
                "group_id": f"text:{e['doc_id']}:{e['paragraph_id']}",
                "doc_id": e["doc_id"],
                "alternatives": [{"paragraph_id": e["paragraph_id"]}],
            }
            for e in task["gold_evidence"]
        ] + [{"group_id": f"visual:{i}", "alternatives": [e]} for i, e in enumerate(task["gold_visual_evidence"])]
    if len({t["task_id"] for t in tasks}) != len(tasks) or len({fingerprint(t["turns"]) for t in tasks}) != len(tasks):
        raise ValueError("Duplicate task ID or complete conversation")
    grouped_split(tasks, 0)
    for task in tasks:
        task.update(split="test", dependency_group=task["leakage_group"])
    counts = Counter(t["core_kind"] for t in tasks)
    quotas = {r["kind"]: r["count"] for r in plan["core_categories"]}
    if any(counts[k] > v for k, v in quotas.items()):
        raise ValueError("A core category exceeds its planned quota")
    if publish and (counts != quotas or Counter(t["language"] for t in tasks) != plan["core_question_languages"]):
        raise ValueError("Cannot publish incomplete core/language quotas")
    output.mkdir(parents=True, exist_ok=True)
    target = output / ("test.jsonl" if publish else "candidates.jsonl")
    view_manifest = publish_views(output, tasks, plan) if publish else {}
    write_jsonl(target, tasks)
    write_json(output / "inherited_source_checks.json", inherited)
    manifest = {
        "status": "core_constructed_pending_full_evaluation" if publish else "in_progress_not_published",
        "tasks": len(tasks),
        "planned_core": 200,
        "planned_scenarios": 240,
        "counts": dict(counts),
        "languages": dict(Counter(t["language"] for t in tasks)),
        "remaining_core": {k: v - counts[k] for k, v in quotas.items()},
        "corpus": str(corpus_path),
        "corpus_sha256": file_hash(corpus_path),
        "pdf_sha256": pdf_hashes,
        "tasks_sha256": file_hash(target),
        "dependency_groups": len({t["dependency_group"] for t in tasks}),
        "inherited_tasks": len(inherited),
        "human_reviewed": False,
        "independent_blind_test": False,
        "source_mapping_check_is_semantic_review": False,
    }
    manifest.update(view_manifest)
    write_json(output / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/current/corpus/papers.json"))
    parser.add_argument("--output", type=Path, default=Path("data/segmentation_test_v2"))
    parser.add_argument("--annotations", type=Path, default=Path("data/segmentation_test_v2/new_annotations.json"))
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    specs = json.loads(args.annotations.read_text()) if args.annotations.exists() else []
    print(json.dumps(build(args.output, args.corpus, specs, args.publish), ensure_ascii=False))


if __name__ == "__main__":
    main()
