"""One indexed-review recovery pass after both original producers terminate.

Retain all first attempts; skip already valid model/assistant reviews. No best-score
selection, generation retries, paid providers or embedding inference are involved.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

from openai import OpenAI

from corecoder.rag.config import configuration
from corecoder.rag.evaluation import JudgeResponseError, fingerprint, load_jsonl, review_packet, write_json
from examples.research.build_unified_testset import file_hash
from examples.research.indexed_answer_review import judge_indexed


def process_identity(pid, expected):
    try:
        root = Path("/proc") / str(pid)
        command = (root / "cmdline").read_bytes()
        fields = (root / "stat").read_text().rsplit(")", 1)[1].split()
    except FileNotFoundError:
        return None
    return fields[19] if expected.encode() in command and fields[0] != "Z" else None


def recover_one(task, record, parent, chunks, client, output):
    target = output / (fingerprint(task["task_id"])[:24] + ".json")
    if target.exists():
        saved = json.loads(target.read_text())
        if saved["prediction_sha256"] != fingerprint(record) or saved["parent_review_attempt_sha256"] != fingerprint(parent):
            raise ValueError("Recovery source or original attempt changed")
        if saved["status"] == "started":
            saved.update(status="interrupted", usage_unknown=bool(saved["provider_attempts"]))
            write_json(target, saved)
        return saved
    packet = review_packet(task, record, chunks)
    if record.get("packet") and fingerprint(packet) != fingerprint(record["packet"]):
        raise ValueError("Re-exported source packet differs from generation")
    attempt = {
        "task_id": task["task_id"],
        "status": "started",
        "prediction_sha256": fingerprint(record),
        "parent_review_attempt_sha256": fingerprint(parent),
        "provider_attempts": 0,
        "usage": None,
        "usage_unknown": False,
        "human_reviewed": False,
    }
    write_json(target, attempt)
    started = time.monotonic()

    def create(**kwargs):
        attempt.update(provider_attempts=attempt["provider_attempts"] + 1, usage_unknown=True)
        write_json(target, attempt)
        return client.chat.completions.create(**kwargs)

    counted = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    try:
        review, diagnostics = judge_indexed(packet, counted)
        attempt.update(status="ok", review=review, diagnostics=diagnostics, usage=diagnostics["usage"])
    except Exception as exc:  # noqa: BLE001 - omit provider error bodies/credentials
        attempt.update(status="failed", error_type=type(exc).__name__)
        if isinstance(exc, JudgeResponseError):
            attempt.update(diagnostics=exc.diagnostics, usage=exc.diagnostics.get("usage"))
    attempt.update(
        usage_unknown=bool(attempt["provider_attempts"]) and attempt["usage"] is None,
        elapsed_seconds=time.monotonic() - started,
    )
    write_json(target, attempt)
    return attempt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".evidencedesk/unified-test-v2"))
    parser.add_argument("--dataset", type=Path, default=Path("data/segmentation_test_v2"))
    args = parser.parse_args()
    root, run, previous, output = args.root, args.root / "single-agent", args.root / "reviews", args.root / "reviews-indexed"
    output.mkdir(exist_ok=True)
    config = json.loads((run / "config.json").read_text())
    identity = {
        "generation_config_sha256": fingerprint(config),
        "model": "deepseek-chat",
        "script_sha256": file_hash(__file__),
        "indexed_judge_sha256": file_hash("examples/research/indexed_answer_review.py"),
        "policy": "One recovery attempt only after failed original review; preserve all raw first failures.",
        "text_only": True,
        "request_timeout": 120,
        "pause_seconds": 6,
        "max_output_tokens": 8192,
    }
    with (output / ".lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        cp = output / "config.json"
        if cp.exists() and json.loads(cp.read_text()) != identity:
            raise ValueError("Recovery configuration changed")
        write_json(cp, identity)
        producers = []
        for name, needle in [("single-agent", "run_unified_testset.py"), ("reviews", "review_unified_testset.py")]:
            pid = int((root / (name + ".pid")).read_text())
            producers.append((pid, needle, process_identity(pid, needle)))
        while True:
            try:
                live = [pid for pid, needle, start in producers if start is not None and process_identity(pid, needle) == start]
            except OSError:
                time.sleep(15)
                continue
            if not live:
                break
            write_json(
                output / "progress.json",
                {"status": "waiting_for_original_generation_and_review", "live_producer_pids": live, "provider_attempts": 0},
            )
            time.sleep(15)
        pinned = {Path(path).resolve(): expected for path, expected in config["files_sha256"].items()}
        for name in ("test.jsonl", "manifest.json", "component_views.json", "boundary.jsonl"):
            path = args.dataset / name
            if pinned.get(path.resolve()) != file_hash(path):
                raise ValueError("Frozen dataset changed")
        tasks = load_jsonl(args.dataset / "test.jsonl")
        records = {}
        for task in tasks:
            name = fingerprint(task["task_id"])[:24] + ".json"
            record = json.loads((run / name).read_text())
            if not record["complete"]:
                raise ValueError("Original generation incomplete; never restart it here")
            records[task["task_id"]] = record
        if len(records) != 200:
            raise ValueError("Expected complete original 200 tasks")
        index = Path(config["index"]) / "generations" / config["index_generation"]
        if hashlib.sha256((index / "chunks.sqlite3").read_bytes()).hexdigest() != config["index_manifest"]["metadata_sha256"]:
            raise ValueError("Original source metadata changed")
        with sqlite3.connect(f"file:{index / 'chunks.sqlite3'}?mode=ro", uri=True) as conn:
            chunks = {c["chunk_id"]: c for row in conn.execute("SELECT data FROM chunks") for c in [json.loads(row[0])]}
        values = configuration(Path.home() / ".bashrc")
        if urlparse(values.get("SJTU_BASE_URL", "")).hostname != "models.sjtu.edu.cn":
            raise ValueError("Only authorized SJTU endpoint is allowed")
        saved = []
        with OpenAI(api_key=values["SJTU_API_KEY"], base_url=values["SJTU_BASE_URL"], timeout=120, max_retries=0) as client:
            for task in tasks:
                name = fingerprint(task["task_id"])[:24] + ".json"
                parent_path = previous / name
                if task["requires_visual"] or not parent_path.exists():
                    continue
                parent = json.loads(parent_path.read_text())
                if parent.get("status") not in ("failed", "interrupted"):
                    continue
                record = records[task["task_id"]]
                assistant_path = previous / "assistant" / name
                if assistant_path.exists():
                    assistant = json.loads(assistant_path.read_text())
                    if (
                        assistant.get("status") != "ok"
                        or assistant.get("prediction_sha256") != fingerprint(record)
                        or assistant.get("parent_review_attempt_sha256") != fingerprint(parent)
                    ):
                        raise ValueError("Assistant fallback is stale; do not skip its integrity failure")
                    continue
                if not record["result"].get("answer", "").strip():
                    continue
                result = recover_one(task, record, parent, chunks, client, output)
                saved.append(result)
                write_json(
                    output / "progress.json",
                    {
                        "status": "recovering_failed_text_reviews",
                        "processed": len(saved),
                        "validated": sum(r["status"] == "ok" for r in saved),
                        "provider_attempts": sum(r["provider_attempts"] for r in saved),
                    },
                )
                print(json.dumps({"task_id": task["task_id"], "status": result["status"]}), flush=True)
                time.sleep(6)
        write_json(
            output / "progress.json",
            {
                "status": "recovery_pass_complete",
                "processed": len(saved),
                "validated": sum(r["status"] == "ok" for r in saved),
                "provider_attempts": sum(r["provider_attempts"] for r in saved),
                "unresolved_text_tasks": [r["task_id"] for r in saved if r["status"] != "ok"],
                "visual_reviews_not_recovered_by_this_text_pass": True,
            },
        )


if __name__ == "__main__":
    main()
