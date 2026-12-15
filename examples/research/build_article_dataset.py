"""Build a source-pinned PDF QA pilot from local, assistant-reviewed annotations.

No generation API is called. Corpus contains native source text only, never labels.
The QASPER-compatible serialization is a storage format, not a QASPER data claim.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import unicodedata
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from corecoder.rag.documents import chunk_documents, load_documents
from corecoder.rag.evaluation import fingerprint, load_jsonl, write_json, write_jsonl
from examples.research.process_article_pdfs import source_path


def normalized_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", value)
    value = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", value)
    return re.sub(r"\s+", " ", value).strip()


def text_blocks(text: str, limit: int = 1200) -> list[str]:
    if limit < 100:
        raise ValueError("Block size must be at least 100 characters")
    blocks = []
    while len(text) > limit:
        stop = text.rfind(". ", limit // 2, limit)
        if stop < 0:
            stop = text.rfind(" ", limit // 2, limit)
        stop = stop + 1 if stop >= 0 else limit
        blocks.append(text[:stop])
        text = text[stop:]
    if text:
        blocks.append(text)
    return blocks


def grouped_split(tasks: list[dict], holdout_count: int) -> list[dict]:
    """Keep shared source paragraphs, related questions and all turns together."""
    parents = {t["task_id"]: t["task_id"] for t in tasks}

    def find(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    owners = {}
    for task in tasks:
        keys = [("evidence", e["doc_id"], e["paragraph_id"]) for e in task["gold_evidence"]]
        keys += [("question", fingerprint(task["turns"]))]
        keys += [("related", x) for x in [task["task_id"]] + task.get("related_task_ids", [])]
        keys += [("element", x["element_id"]) for x in task.get("gold_visual_evidence", [])]
        for key in keys:
            if key in owners:
                parents[find(task["task_id"])] = find(owners[key])
            else:
                owners[key] = task["task_id"]
    groups = {}
    for task in tasks:
        groups.setdefault(find(task["task_id"]), []).append(task)
    candidates = [g for g in groups.values() if not any(t.get("prior_model_probe", False) for t in g)]
    candidates.sort(
        key=lambda g: (not any(t["task_type"] == "cross_document" for t in g), fingerprint(sorted(t["task_id"] for t in g)))
    )
    choices = {0: []}
    for group in candidates:
        for count, selected in list(choices.items()):
            total = count + len(group)
            if total <= holdout_count and total not in choices:
                choices[total] = selected + [group]
    if holdout_count not in choices:
        raise ValueError("Requested split cannot preserve evidence/dependency groups")
    reserved = {t["task_id"] for g in choices[holdout_count] for t in g}
    for group in groups.values():
        group_id = fingerprint(sorted(t["task_id"] for t in group))[:16]
        for task in group:
            task["split"] = "holdout" if task["task_id"] in reserved else "dev"
            task["leakage_group"] = group_id
    return tasks


def build_dataset(input_dir: Path, output: Path, annotation_path: Path, holdout_count: int = 30) -> dict:
    import json

    from pypdf import PdfReader

    annotations = json.loads(annotation_path.read_text())
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists():
        raise ValueError("Use a new version/output directory; frozen datasets are not overwritten")
    corpus, sources, page_texts, source_map = {}, [], {}, []
    for paper in annotations["papers"]:
        path = source_path(input_dir, paper["file"])
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != paper["sha256"]:
            raise ValueError(f"Source PDF changed: {paper['file']}")
        sections = []
        for page_number, page in enumerate(PdfReader(path).pages, 1):
            text = normalized_text(page.extract_text() or "")
            if not text:
                raise ValueError("This native-text dataset does not support blank/scanned pages")
            blocks = text_blocks(text)
            assert "".join(blocks) == text
            sections.append({"section_name": f"PDF page {page_number}", "page": page_number, "paragraphs": blocks})
            page_texts[(paper["id"], page_number)] = text
            offset = 0
            for i, block in enumerate(blocks):
                source_map.append(
                    {
                        "doc_id": paper["id"],
                        "paragraph_id": f"s{page_number - 1}:p{i}",
                        "page": page_number,
                        "start": offset,
                        "end": offset + len(block),
                        "pdf_sha256": digest,
                    }
                )
                offset += len(block)
        corpus[paper["id"]] = {"title": paper["title"], "abstract": "", "source_url": str(path), "full_text": sections}
        sources.append({**paper, "pages": len(sections)})
    corpus_path = output / "corpus" / "papers.json"
    write_json(corpus_path, corpus)
    documents = load_documents(corpus_path)
    docs = {d.doc_id: d for d in documents}
    mapping = {(x["doc_id"], x["paragraph_id"]): x for x in source_map}
    tasks = []
    for spec in annotations["tasks"]:
        evidence, spans = {}, []
        for item in spec.get("sources", []):
            doc_id, page = item["doc_id"], item["page"]
            text = page_texts[(doc_id, page)]
            start_anchor, end_anchor = normalized_text(item["start"]), normalized_text(item["end"])
            if text.count(start_anchor) != 1:
                raise ValueError(f"Nonunique/missing source anchor: {spec['task_id']}: {start_anchor}")
            start = text.index(start_anchor)
            end = text.find(end_anchor, start)
            if end < 0:
                raise ValueError(f"Missing source end: {spec['task_id']}: {end_anchor}")
            end += len(end_anchor)
            if end - start > 2200:
                raise ValueError(f"Evidence span too broad: {spec['task_id']}")
            spans.append(
                {
                    "doc_id": doc_id,
                    "page": page,
                    "start": start,
                    "end": end,
                    "text": text[start:end],
                    "pdf_sha256": next(p["sha256"] for p in sources if p["id"] == doc_id),
                }
            )
            for para in docs[doc_id].paragraphs:
                m = mapping[(doc_id, para.paragraph_id)]
                if m["page"] == page and m["start"] < end and m["end"] > start:
                    evidence[(doc_id, para.paragraph_id)] = {
                        "doc_id": doc_id,
                        "paragraph_id": para.paragraph_id,
                        "text": para.text,
                    }
        visual = []
        for item in spec.get("visual_sources", []):
            image = Path(item["image"])
            if not image.is_file():
                raise ValueError(f"Missing source image: {image}")
            if item["pdf_sha256"] != next(p["sha256"] for p in sources if p["id"] == item["doc_id"]):
                raise ValueError("Visual evidence source version mismatch")
            image_hash = hashlib.sha256(image.read_bytes()).hexdigest()
            stored_image = output / "corpus" / "assets" / f"{image_hash}.png"
            stored_image.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(image, stored_image)
            visual.append({**item, "image": str(stored_image.resolve()), "image_sha256": image_hash})
        turns = [{"role": "user", "content": q} for q in spec.get("questions", [spec["question"]])]
        task = {k: v for k, v in spec.items() if k not in ["sources", "visual_sources", "questions"]}
        task.update(
            split="",
            source_split="user_pdf",
            dataset_role="segmentation_pilot",
            origin="assistant_authored_source_grounded",
            turns=turns,
            question=turns[-1]["content"],
            gold_evidence=list(evidence.values()),
            gold_paragraph_ids=[x[1] for x in evidence],
            gold_spans=spans,
            gold_visual_evidence=visual,
            requires_visual=bool(visual),
            answer_type="unanswerable"
            if spec["unanswerable"]
            else ("comparison" if spec["task_type"] == "cross_document" else "free_form"),
            score_eligible=not bool(visual),
            component_score_eligible=True,
            review={
                "reviewer_type": "assistant",
                "human_reviewed": False,
                "evidence_mapping_verified": True,
                "semantic_review_status": "assistant_reviewed",
                "not_independent_human_gold": True,
            },
        )
        if task["unanswerable"] and (evidence or visual):
            raise ValueError("Unanswerable tasks must not have positive gold evidence")
        if not task["unanswerable"] and not (evidence or visual):
            raise ValueError("Answerable task lacks source evidence")
        if not set(task["doc_ids"]) <= docs.keys() or any(
            x["doc_id"] not in task["doc_ids"] for x in list(evidence.values()) + visual
        ):
            raise ValueError("Evidence/doc scope mismatch")
        if len(task["expected_points"]) == 0 or len(task["reference_answers"]) == 0:
            raise ValueError("Task needs an answer rubric")
        if len(turns) > 1 and len(spec.get("turn_rubrics", [])) != len(turns):
            raise ValueError("Each turn needs its own rubric, never inject gold assistant turns")
        tasks.append(task)
    if len({t["task_id"] for t in tasks}) != len(tasks):
        raise ValueError("Duplicate task IDs")
    ids = {t["task_id"] for t in tasks}
    if any(not set(t.get("related_task_ids", [])) <= ids for t in tasks):
        raise ValueError("Unknown related task ID")
    grouped_split(tasks, holdout_count)
    for split in ["dev", "holdout"]:
        write_jsonl(output / "eval" / f"{split}.jsonl", [t for t in tasks if t["split"] == split])
    write_jsonl(output / "source_map.jsonl", source_map)
    chunks = chunk_documents(documents, 350)
    write_jsonl(output / "chunks.jsonl", [asdict(c) for c in chunks])
    manifest = {
        "version": "segmentation-pilot-v1",
        "annotation_sha256": hashlib.sha256(annotation_path.read_bytes()).hexdigest(),
        "sources": sources,
        "papers": len(sources),
        "pages": sum(x["pages"] for x in sources),
        "paragraphs": len(source_map),
        "chunks": len(chunks),
        "chunk_tokens": 350,
        "tasks": len(tasks),
        "user_turns": sum(len(t["turns"]) for t in tasks),
        "task_types": dict(Counter(t["task_type"] for t in tasks)),
        "groups": len({t["leakage_group"] for t in tasks}),
        "splits": {},
        "source_documents_disjoint": False,
        "normalization": "Unicode NFKC; join line-end hyphens; collapse whitespace; source offsets refer to normalized pages",
        "model_plan": {"generation": "qwen", "vision": "qwen3.8-27b"},
        "api_calls": 0,
        "holdout_predictions_run": False,
        "human_reviewed": False,
        "independent_benchmark": False,
        "visual_e2e_enabled": False,
        "corpus_sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest(),
    }
    for split in ["dev", "holdout"]:
        selected = [t for t in tasks if t["split"] == split]
        manifest["splits"][split] = {
            "tasks": len(selected),
            "user_turns": sum(len(t["turns"]) for t in selected),
            "groups": len({t["leakage_group"] for t in selected}),
            "task_types": dict(Counter(t["task_type"] for t in selected)),
            "score_eligible": sum(t["score_eligible"] for t in selected),
            "requires_visual": sum(t["requires_visual"] for t in selected),
            "sha256": hashlib.sha256((output / "eval" / f"{split}.jsonl").read_bytes()).hexdigest(),
        }
    dev, held = (load_jsonl(output / "eval" / f"{s}.jsonl") for s in ["dev", "holdout"])
    assert not {t["leakage_group"] for t in dev} & {t["leakage_group"] for t in held}
    assert not any(t.get("prior_model_probe") for t in held)
    write_json(output / "manifest.json", manifest)
    return manifest


def main():
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("article_pdfs"))
    parser.add_argument("--output", type=Path, default=Path("data/segmentation_v1"))
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--holdout-count", type=int, default=30)
    args = parser.parse_args()
    print(json.dumps(build_dataset(args.input, args.output, args.annotations, args.holdout_count), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
