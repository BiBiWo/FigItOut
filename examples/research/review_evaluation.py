"""Auditable SJTU model-assisted answer review, separate from answer generation.

Exact quote validation is necessary but cannot prove semantic judgments correct.
Reports explicitly retain reviewer provenance, coverage and service failures.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

from corecoder.rag.evaluation import (
    JudgeResponseError,
    evaluate,
    fingerprint,
    judge_packet,
    load_jsonl,
    review_packet,
    summarize,
    validate_review,
    write_json,
    write_jsonl,
    write_summary,
)
from corecoder.rag.index import KnowledgeBase
from examples.research.run_evaluation import ARMS, file_hash, jobs_for


def empty_answer_review(packet):
    return validate_review(
        packet,
        {
            "task_id": packet["task_id"],
            "arm": packet["arm"],
            "packet_sha256": packet["packet_sha256"],
            "reviewer_type": "rule",
            "reviewer": "empty-answer-v1",
            "human_reviewed": False,
            "points": [False] * len(packet["task"]["expected_points"]),
            "constraints_met": False,
            "refusal_correct": False,
            "claims": [],
            "supported_citations": [],
            "gold_evidence_support": [],
        },
    )


def build_report(tasks, predictions, chunks, reviews, split):
    arms, rows, packets = {}, [], []
    for arm in ARMS:
        applicable = [t for t, selected in jobs_for(tasks) if selected == arm]
        selected_predictions = [p for p in predictions if p["arm"] == arm]
        selected_reviews = [r for r in reviews if r["arm"] == arm]
        report, arm_packets = evaluate(applicable, selected_predictions, chunks, selected_reviews)
        arms[arm] = report["arms"].get(
            arm,
            {
                **summarize([]),
                "expected_tasks": len(applicable),
                "missing_task_ids": [t["task_id"] for t in applicable],
                "complete_predictions": not applicable,
                "complete_answer_review": not applicable,
            },
        )
        rows += report["rows"]
        packets += arm_packets
    matched = []
    for arm in ARMS:
        cross = [
            t for t in tasks if t["task_type"] == "cross_document" and len(t["doc_ids"]) == 2 and t.get("score_eligible", True)
        ]
        ids = {t["task_id"] for t in cross}
        report, _ = evaluate(
            cross,
            [p for p in predictions if p["arm"] == arm and p["task_id"] in ids],
            chunks,
            [r for r in reviews if r["arm"] == arm and r["task_id"] in ids],
        )
        if arm in report["arms"]:
            matched.append((arm, report["arms"][arm]))
    claims = Counter(c["verdict"] for r in reviews for c in r["claims"])
    operations = {}
    for arm in ARMS:
        selected = [p for p in predictions if p["arm"] == arm]
        operations[arm] = {
            "statuses": dict(Counter(p["result"]["status"] for p in selected)),
            "provider_attempts": sum(p["result"].get("usage", {}).get("provider_attempts", 0) for p in selected),
            "reported_tokens": sum(
                p["result"].get("usage", {}).get(k, 0) for p in selected for k in ("prompt_tokens", "completion_tokens")
            ),
            "unreported_calls": sum(p["result"].get("usage", {}).get("unreported_calls", 0) for p in selected),
            "inflight_usage_unknown": sum(bool(p.get("inflight_usage_unknown")) for p in selected),
            "mean_task_seconds": sum(p.get("elapsed_seconds", 0) for p in selected) / len(selected) if selected else None,
        }
    return {
        "protocol": "segmentation-text-answer-review-v1",
        "split": split,
        "holdout_predictions": split == "holdout",
        "arms": arms,
        "rows": rows,
        "matched_two_paper_cross_document": dict(matched),
        "operations": operations,
        "source_predictions_sha256": fingerprint(predictions),
        "source_tasks_sha256": fingerprint(tasks),
        "source_chunks_sha256": fingerprint(chunks),
        "reviewer_counts": dict(Counter(r["reviewer_type"] for r in reviews)),
        "reviewer_names": dict(Counter(r["reviewer"] for r in reviews)),
        "review_method_counts": dict(Counter(r.get("review_method", r["reviewer_type"]) for r in reviews)),
        "reviewed_claim_counts": dict(claims),
        "human_reviewed": False,
        "caveats": [
            "Assistant-created source-grounded pilot, not an external benchmark or independent human review.",
            "Model judgments and claim segmentation can be wrong; exact quotes only validate provenance.",
            "Empty failed answers count as unsuccessful, with no vacuous faithfulness score.",
            "Team retrieval@5 omitted; compare team task quality only on matched two-paper cross-document tasks.",
            "Incomplete review coverage is not counted as a passing result.",
        ],
    }, packets


def review_run(tasks, predictions, chunks, directory, client, model, *, split, pause=6, max_reviews=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    task_map = {t["task_id"]: t for t in tasks}
    attempts_path = directory / "attempts.jsonl"
    attempts = load_jsonl(attempts_path) if attempts_path.exists() else []
    for attempt in attempts:
        if attempt["status"] == "started":
            attempt.update(status="interrupted", usage_unknown=True)
    write_jsonl(attempts_path, attempts)
    reviews, requested = [], 0
    for prediction in predictions:
        packet = review_packet(task_map[prediction["task_id"]], prediction, chunks)
        path = directory / (fingerprint([packet["task_id"], packet["arm"]])[:24] + ".json")
        if path.exists():
            reviews.append(validate_review(packet, json.loads(path.read_text())))
            continue
        if not packet["answer"].strip():
            review = empty_answer_review(packet)
        else:
            if max_reviews is not None and requested >= max_reviews:
                continue
            matching = [a for a in attempts if a["packet_sha256"] == packet["packet_sha256"]]
            if len(matching) >= 3:
                continue
            if requested:
                time.sleep(pause)
            attempt = {
                "packet_sha256": packet["packet_sha256"],
                "task_id": packet["task_id"],
                "arm": packet["arm"],
                "status": "started",
                "model": model,
                "started_unix": time.time(),
            }
            attempts.append(attempt)
            write_jsonl(attempts_path, attempts)
            requested += 1
            start = time.monotonic()
            try:
                review = judge_packet(packet, client, model)
                attempt.update(status="ok", usage=review.get("usage"), usage_unknown=review.get("usage") is None)
            except Exception as exc:  # noqa: BLE001 - retain failures without raw provider bodies
                attempt.update(status="failed", error_type=type(exc).__name__)
                if isinstance(exc, JudgeResponseError):
                    attempt["diagnostics"] = exc.diagnostics
                    attempt["usage"] = exc.diagnostics.get("usage")
                    attempt["usage_unknown"] = exc.diagnostics.get("usage") is None
                else:
                    attempt["usage_unknown"] = True
                review = None
            finally:
                attempt["elapsed_seconds"] = time.monotonic() - start
                write_jsonl(attempts_path, attempts)
            print(
                json.dumps({"task_id": packet["task_id"], "arm": packet["arm"], "review_status": attempt["status"]}), flush=True
            )
            if review is None:
                continue
        write_json(path, review)
        reviews.append(review)
    report, packets = build_report(tasks, predictions, chunks, reviews, split)
    report.update(
        judge_model=model,
        judge_provider_attempts=len(attempts),
        judge_reported_tokens=sum((a.get("usage") or {}).get("total_tokens", 0) for a in attempts),
        judge_usage_unknown=sum(bool(a.get("usage_unknown")) or a.get("status") == "started" for a in attempts),
        review_code_sha256=file_hash(__file__),
    )
    write_json(directory / "report.json", report)
    write_jsonl(directory / "reviews.jsonl", reviews)
    write_jsonl(directory / "packets.jsonl", packets)
    write_summary(directory / "report.md", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--shell-config", type=Path)
    parser.add_argument("--pause", type=float, default=6)
    parser.add_argument("--max-reviews", type=int)
    args = parser.parse_args()
    if not 0 <= args.pause <= 60 or (args.max_reviews is not None and args.max_reviews < 1):
        raise ValueError("Invalid review request limits")
    config = json.loads(args.config.read_text())
    meta = json.loads((args.run_dir / "run.json").read_text())
    if meta["config_sha256"] != fingerprint(config):
        raise ValueError("Run belongs to another configuration")
    for path, expected in config["files_sha256"].items():
        if path.startswith("data/") and file_hash(path) != expected:
            raise ValueError("Corpus or tasks changed since generation")
    root = Path(config["index"])
    generation = (root / "CURRENT").read_text().strip()
    manifest = json.loads((root / "generations" / generation / "manifest.json").read_text())
    if manifest != config["index_manifest"]:
        raise ValueError("Index changed since generation")
    kb = KnowledgeBase(root, SimpleNamespace(fingerprint=manifest["embedding_fingerprint"]))
    tasks = load_jsonl(config["task_paths"][meta["split"]])
    predictions = load_jsonl(args.run_dir / "predictions.jsonl")
    if fingerprint(tasks) != meta["tasks_sha256"]:
        raise ValueError("Task contents changed since generation")
    import fcntl

    from openai import OpenAI

    from corecoder.rag.config import configuration

    values = configuration(args.shell_config)
    if urlparse(values["SJTU_BASE_URL"]).hostname != config["generation"]["host"]:
        raise ValueError("Review endpoint differs from authorized SJTU snapshot")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with OpenAI(api_key=values["SJTU_API_KEY"], base_url=values["SJTU_BASE_URL"], timeout=60, max_retries=0) as client:
            review_run(
                tasks,
                predictions,
                {c["chunk_id"]: c for c in kb._chunks},
                args.output_dir,
                client,
                config["generation"]["model"],
                split=meta["split"],
                pause=args.pause,
                max_reviews=args.max_reviews,
            )


if __name__ == "__main__":
    main()
