"""Source-image component runs and assistant/human review packets; never a blind benchmark.

Generation receives only the original question and selected paper, not gold
rectangles, reference answers or review records. Run sequentially after the text
experiment to avoid competing for the same SJTU quota.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from corecoder.rag.evaluation import fingerprint, load_jsonl, write_json, write_jsonl
from corecoder.rag.research import ResearchRunner
from corecoder.rag.visual import SOURCE_FIELDS, VisualStore
from examples.research.run_evaluation import failure_result, file_hash, validate_snapshot

IMAGE_FIELDS = (
    "visual_id",
    "doc_id",
    "source",
    "source_version",
    "pdf_sha256",
    "page",
    "bbox",
    "image",
    "image_sha256",
    "element_type",
)


def visual_tasks(tasks):
    if not tasks or any(t.get("split") != "dev" for t in tasks):
        raise ValueError("Visual component accepts development tasks only; no renamed holdout files")
    selected = [t for t in tasks if t.get("requires_visual") and t.get("component_score_eligible")]
    if not selected or any(
        len(t["doc_ids"]) != 1 or len(t["turns"]) != 1 or t["turns"][0] != {"role": "user", "content": t["question"]}
        for t in selected
    ):
        raise ValueError("Visual component requires original single-turn, single-paper tasks")
    return selected


def covers(candidate, target):
    if any(candidate[k] != target[k] for k in ("doc_id", "pdf_sha256", "page")):
        return False
    a, b = candidate["bbox"], target["bbox"]
    return a[0] <= b[0] + 1e-3 and a[1] <= b[1] + 1e-3 and a[2] >= b[2] - 1e-3 and a[3] >= b[3] - 1e-3


def source_recall(task, identifiers, store):
    targets = task["gold_visual_evidence"]
    if not targets:
        raise ValueError("Visual task has no source region")
    return sum(
        any(cid in store.records and covers(store.records[cid], target) for cid in identifiers) for target in targets
    ) / len(targets)


def manifest_for(tasks, config, store, kb, pause=6):
    versions = {d["doc_id"]: d for d in kb.list_documents()}
    for task in tasks:
        for target in task["gold_visual_evidence"]:
            doc = versions[target["doc_id"]]
            if file_hash(doc["source"]) != target["pdf_sha256"] or file_hash(target["image"]) != target["image_sha256"]:
                raise ValueError("Gold source PDF/image changed")
            exact = [r for r in store.records.values() if covers(r, target) and covers(target, r)]
            if not exact or any(r["source_version"] != doc["source_version"] for r in exact):
                raise ValueError("Requested source rectangle absent or stale in source-only catalog")
    return {
        "protocol": "segmentation-visual-development-v1",
        "blind_benchmark": False,
        "prior_visual_probes": True,
        "component_only": True,
        "task_ids": [t["task_id"] for t in tasks],
        "tasks_sha256": fingerprint(tasks),
        "inference_config_sha256": fingerprint(config),
        "catalog_sha256": file_hash(store.path / "catalog.json"),
        "runner_source_sha256": file_hash(__file__),
        "controller": "qwen",
        "vision": "qwen3.8-27b",
        "unique_source_regions": len(
            {(g["doc_id"], g["page"], tuple(g["bbox"])) for t in tasks for g in t["gold_visual_evidence"]}
        ),
        "gold_inputs_sent_to_generation": False,
        "pause_between_tasks_seconds": pause,
        "review": "Direct original-image inspection; source anchors/labels do not become model evidence or index text.",
    }


def packet_for(task, result, runner, store, kb):
    reads = list(
        dict.fromkeys(
            cid
            for e in result.get("trace", [])
            if e.get("event") == "tool_end" and e.get("tool") == "read_figure"
            for cid in e.get("result_ids", [])
        )
    )
    images = {cid: store.source(cid, kb, task["doc_ids"][0]) for cid in reads}
    cited = [c for c in result.get("citations", []) if c.get("kind") == "visual"]
    for citation in cited:
        row = images.get(citation["chunk_id"])
        if row is None or any(citation.get(k) != row.get(k) for k in SOURCE_FIELDS):
            raise ValueError("Citation was not actually read from the pinned source image")
    searches = [
        e.get("visual_result_ids", [])
        for e in result.get("trace", [])
        if e.get("event") == "tool_end" and e.get("tool") == "search_figures"
    ]
    first = searches[0][:5] if searches else []
    cited_ids = [c["chunk_id"] for c in cited]
    packet = {
        "task_id": task["task_id"],
        "task": task,
        "answer": result.get("answer", ""),
        "status": result["status"],
        "source_images": [{k: row[k] for k in IMAGE_FIELDS} for row in images.values()],
        "read_text_chunks": [kb.read(cid) for cid, evidence in runner.evidence.items() if evidence.get("kind") != "visual"],
        "valid_visual_citation_ids": cited_ids,
        "all_answer_citation_ids": [c["chunk_id"] for c in result.get("citations", [])],
        "visual_hit_at_5": int(source_recall(task, first, store) > 0),
        "visual_recall_at_5": source_recall(task, first, store),
        "visual_source_read_recall": source_recall(task, reads, store),
        "visual_citation_source_recall": source_recall(task, cited_ids, store),
        "usage": result.get("usage", {}),
        "human_reviewed": False,
        "blind_benchmark": False,
    }
    # Vision observations stay only in the raw run, never in the source-review packet.
    packet["packet_sha256"] = fingerprint(packet)
    return packet


def validate_image_review(packet, review):
    if review.get("packet_sha256") != packet["packet_sha256"] or review.get("task_id") != packet["task_id"]:
        raise ValueError("Stale or mismatched visual review")
    if review.get("reviewer_type") not in {"llm", "human", "rule"} or not review.get("reviewer"):
        raise ValueError("Review must identify its actual reviewer")
    if type(review.get("human_reviewed")) is not bool or review["human_reviewed"] != (review["reviewer_type"] == "human"):
        raise ValueError("Assistant/model reviews cannot be labeled human")
    points = review.get("points")
    if (
        not isinstance(points, list)
        or len(points) != len(packet["task"]["expected_points"])
        or any(type(x) is not bool for x in points)
    ):
        raise ValueError("One boolean per reference point required")
    if (
        type(review.get("constraints_met")) is not bool
        or not isinstance(review.get("claims"), list)
        or not isinstance(review.get("supported_visual_citations"), list)
    ):
        raise ValueError("Missing review decisions")
    visual = {r["visual_id"]: r for r in packet["source_images"]}
    text = {r["chunk_id"]: r for r in packet["read_text_chunks"]}
    for row in visual.values():
        if file_hash(row["image"]) != row["image_sha256"] or file_hash(row["source"]) != row["pdf_sha256"]:
            raise ValueError("Reviewed original image/PDF changed")
    for claim in review["claims"]:
        if (
            not claim.get("answer_quote")
            or claim["answer_quote"] not in packet["answer"]
            or claim.get("verdict") not in {"supported", "unsupported", "uncertain"}
            or not claim.get("reason")
        ):
            raise ValueError("Claim must quote the answer and explain its verdict")
        support = claim.get("support", [])
        if claim["verdict"] == "supported" and not support:
            raise ValueError("Supported visual claim needs actually read source")
        for item in support:
            if "visual_id" in item:
                source = visual.get(item["visual_id"])
                if source is None or item.get("image_sha256") != source["image_sha256"] or not item.get("reason"):
                    raise ValueError("Image support must bind an actually read original image and explanation")
            elif item.get("chunk_id") not in text or not item.get("quote") or item["quote"] not in text[item["chunk_id"]]["text"]:
                raise ValueError("Text support must quote actual original text")
    for citation in review["supported_visual_citations"]:
        if citation.get("visual_id") not in packet["valid_visual_citation_ids"] or not citation.get("reason"):
            raise ValueError("Unsupported/unread visual citation cannot be accepted")
    if review["reviewer_type"] == "rule" and (
        packet["answer"].strip()
        or any(points)
        or review["constraints_met"]
        or review["claims"]
        or review["supported_visual_citations"]
    ):
        raise ValueError("Empty-answer rule cannot claim semantic success")
    return review


def score_packets(packets, reviews):
    if len({p["task_id"] for p in packets}) != len(packets):
        raise ValueError("Duplicate visual prediction")
    if any(fingerprint({k: v for k, v in p.items() if k != "packet_sha256"}) != p["packet_sha256"] for p in packets):
        raise ValueError("Visual packet changed after export")
    if len({r["task_id"] for r in reviews}) != len(reviews):
        raise ValueError("Duplicate visual review")
    review_map = {r["task_id"]: r for r in reviews}
    if set(review_map) - {p["task_id"] for p in packets}:
        raise ValueError("Review for missing visual prediction")
    rows = []
    for packet in packets:
        review = review_map.get(packet["task_id"])
        if review is None and not packet["answer"].strip():
            review = {
                "task_id": packet["task_id"],
                "packet_sha256": packet["packet_sha256"],
                "reviewer_type": "rule",
                "reviewer": "empty-answer-v1",
                "human_reviewed": False,
                "points": [False] * len(packet["task"]["expected_points"]),
                "constraints_met": False,
                "claims": [],
                "supported_visual_citations": [],
            }
        metrics = {
            k: packet[k]
            for k in ("visual_hit_at_5", "visual_recall_at_5", "visual_source_read_recall", "visual_citation_source_recall")
        }
        metrics.update(task_success=None, faithfulness=None, unsupported_claim_rate=None, uncertain_claim_rate=None)
        if review is not None:
            validate_image_review(packet, review)
            counts = Counter(c["verdict"] for c in review["claims"])
            claims = len(review["claims"])
            if claims:
                metrics.update(
                    faithfulness=counts["supported"] / claims,
                    unsupported_claim_rate=counts["unsupported"] / claims,
                    uncertain_claim_rate=counts["uncertain"] / claims,
                )
            supported = {c["visual_id"] for c in review["supported_visual_citations"]}
            metrics["task_success"] = int(
                packet["status"] == "ok"
                and bool(packet["answer"].strip())
                and bool(claims)
                and all(review["points"])
                and review["constraints_met"]
                and counts["supported"] == claims
                and bool(packet["valid_visual_citation_ids"])
                and set(packet["valid_visual_citation_ids"]) <= supported
                and packet["visual_citation_source_recall"] == 1
            )
        rows.append(
            {
                "task_id": packet["task_id"],
                "status": packet["status"],
                "reviewed": review is not None,
                "metrics": metrics,
                "reviewer": review["reviewer"] if review else None,
            }
        )
    names = rows[0]["metrics"] if rows else []
    return {
        "component_only": True,
        "blind_benchmark": False,
        "tasks": len(packets),
        "reviewed": sum(r["reviewed"] for r in rows),
        "complete_review": bool(rows) and all(r["reviewed"] for r in rows),
        "metrics": {
            key: {"mean": sum(values) / len(values) if values else None, "n": len(values)}
            for key in names
            for values in [[r["metrics"][key] for r in rows if r["metrics"][key] is not None]]
        },
        "rows": rows,
        "caveat": "Original-image evidence and assistant/model judgments; program checks provenance, not semantic correctness. Known development regions, not blind/human benchmark.",
    }


def run_tasks(tasks, config, kb, store, factory, vision_factory, directory, *, max_tasks=None, pause=6):
    if not 0 <= pause <= 60 or (max_tasks is not None and (type(max_tasks) is not int or max_tasks < 1)):
        raise ValueError("Invalid visual request limits")
    manifest = manifest_for(tasks, config, store, kb, pause)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Visual run configuration/source changed")
    write_json(manifest_path, manifest)
    attempted, packets = 0, []
    for task in tasks:
        path = directory / (fingerprint(task["task_id"])[:24] + ".json")
        if path.exists():
            record = json.loads(path.read_text())
            if not record["complete"]:
                record.update(complete=True, inflight_usage_unknown=True, result=failure_result("interrupted_inflight_job"))
                # Empty failed packet still has its original task and explicitly zero known reads.
                runner = type("Unstarted", (), {"evidence": {}})()
                record["packet"] = packet_for(task, record["result"], runner, store, kb)
                write_json(path, record)
            packets.append(record["packet"])
            continue
        if max_tasks is not None and attempted >= max_tasks:
            break
        if attempted:
            time.sleep(pause)
        record = {"task_id": task["task_id"], "complete": False}
        write_json(path, record)
        started = time.monotonic()
        runner = ResearchRunner(
            kb,
            factory(),
            doc_id=task["doc_ids"][0],
            **config["features"],
            **config["limits_per_turn"],
            visual_store=store,
            model_factories={"read_figure": vision_factory},
        )
        result = runner.run(task["question"])
        record.update(
            result=result,
            packet=packet_for(task, result, runner, store, kb),
            complete=True,
            elapsed_seconds=time.monotonic() - started,
        )
        runner.save(path.with_suffix(".session.json"))
        write_json(path, record)
        packets.append(record["packet"])
        attempted += 1
        print(json.dumps({"task_id": task["task_id"], "status": result["status"]}), flush=True)
        write_jsonl(directory / "packets.jsonl", packets)
    write_jsonl(directory / "packets.jsonl", packets)
    return packets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "score"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--shell-config", type=Path)
    parser.add_argument("--max-tasks", type=int)
    parser.add_argument("--pause", type=float, default=6)
    args = parser.parse_args()
    if not 0 <= args.pause <= 60 or (args.max_tasks is not None and args.max_tasks < 1):
        raise ValueError("Invalid visual request limits")
    config = json.loads(args.config.read_text())
    if args.command == "score":
        packets = load_jsonl(args.run_dir / "packets.jsonl")
        report = score_packets(packets, load_jsonl(args.reviews) if args.reviews else [])
        manifest = json.loads((args.run_dir / "manifest.json").read_text())
        report["expected_tasks"] = len(manifest["task_ids"])
        report["complete_predictions"] = {p["task_id"] for p in packets} == set(manifest["task_ids"])
        if report["complete_predictions"] and fingerprint([p["task"] for p in packets]) != manifest["tasks_sha256"]:
            raise ValueError("Visual prediction labels differ from original frozen tasks")
        report["provider_attempts"] = sum(p["usage"].get("provider_attempts", 0) for p in packets)
        report["unreported_calls"] = sum(p["usage"].get("unreported_calls", 0) for p in packets)
        report["reported_tokens"] = sum(p["usage"].get(k, 0) for p in packets for k in ("prompt_tokens", "completion_tokens"))
        report["unique_source_regions"] = manifest["unique_source_regions"]
        report["reviewer_names"] = dict(Counter(r["reviewer"] for r in load_jsonl(args.reviews))) if args.reviews else {}
        report["score_code_sha256"] = file_hash(__file__)
        write_json(args.run_dir / "report.json", report)
        return
    tasks = visual_tasks(validate_snapshot(config, "dev"))
    from types import SimpleNamespace

    from corecoder.rag.index import KnowledgeBase

    root = Path(config["index"])
    store = VisualStore(root / "visuals")
    if args.command == "prepare":
        kb = KnowledgeBase(root, SimpleNamespace(fingerprint=config["index_manifest"]["embedding_fingerprint"]))
        manifest = manifest_for(tasks, config, store, kb, args.pause)
        args.run_dir.mkdir(parents=True, exist_ok=True)
        path = args.run_dir / "manifest.json"
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise ValueError("Do not overwrite a different visual snapshot")
        write_json(path, manifest)
        print(json.dumps({"tasks": len(tasks), "source_regions": manifest["unique_source_regions"], "blind_benchmark": False}))
        return
    import fcntl
    from dataclasses import replace
    from urllib.parse import urlparse

    from corecoder.rag.config import ResearchConfig, configuration, make_embedder
    from corecoder.rag.reranking import CrossEncoderReranker

    values = configuration(args.shell_config)
    if urlparse(values["SJTU_BASE_URL"]).hostname != config["generation"]["host"]:
        raise ValueError("Vision endpoint differs from authorized SJTU snapshot")
    model = ResearchConfig(
        "qwen", values["SJTU_API_KEY"], values["SJTU_BASE_URL"], max_output_tokens=config["limits_per_turn"]["max_output_tokens"]
    )
    vision = replace(model, model="qwen3.8-27b")
    values.update(
        EVIDENCEDESK_LOCAL_MODEL=config["embedding"]["model"],
        EVIDENCEDESK_LOCAL_REVISION=config["embedding"]["revision"],
        EVIDENCEDESK_CPU_THREADS=str(config["embedding"]["cpu_threads"]),
    )
    reranker = (
        CrossEncoderReranker(config["reranking"]["model"], config["reranking"]["revision"])
        if config["reranking"]["model"]
        else None
    )
    kb = KnowledgeBase(root, make_embedder(values), reranker=reranker, rerank_candidates=config["reranking"]["candidates"])
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with (args.run_dir / ".lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_tasks(
            tasks, config, kb, store, model.make_llm, vision.make_llm, args.run_dir, max_tasks=args.max_tasks, pause=args.pause
        )


if __name__ == "__main__":
    main()
