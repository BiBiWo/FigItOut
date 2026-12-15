"""Review a complete frozen200 run using source-indexed text/image judgments.

No generation, no embedding inference, no retry selection, and no missing-review
zero filling. Invoke only after choosing the protocol on separate diagnostics.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

from openai import OpenAI, RateLimitError

from corecoder.rag import documents, evaluation, index, research, visual
from corecoder.rag.config import configuration
from corecoder.rag.evaluation import JudgeResponseError, fingerprint, load_jsonl, review_packet, write_json
from examples.research import evaluate_visual_tasks, indexed_answer_review, indexed_visual_review, review_unified_testset
from examples.research.review_evaluation import empty_answer_review


def process_one(task, record, kb, store, client, directory):
    """Count actual client invocations, retain failed/in-flight attempts on resume."""
    if record.get("complete") is not True:
        raise ValueError("Generation is incomplete")
    target = directory / (fingerprint(task["task_id"])[:24] + ".json")
    packet = record.get("packet")
    if packet is None:
        packet = (
            evaluate_visual_tasks.packet_for(task, record["result"], SimpleNamespace(evidence={}), store, kb)
            if task["requires_visual"]
            else review_packet(task, record, kb._by_id)
        )
    if fingerprint({k: v for k, v in packet.items() if k != "packet_sha256"}) != packet["packet_sha256"]:
        raise ValueError("Review packet changed")
    if fingerprint(packet["task"]) != fingerprint(task) or not packet["task_id"] == record["task_id"] == task["task_id"]:
        raise ValueError("Review task differs from frozen prediction")
    if packet["answer"] != record["result"]["answer"] or packet["status"] != record["result"]["status"]:
        raise ValueError("Packet answer/status differs from original result")
    if "arm" in packet and packet["arm"] != record["arm"]:
        raise ValueError("Packet belongs to another generation arm")
    identity = {"task_id": task["task_id"], "prediction_sha256": fingerprint(record), "packet_sha256": packet["packet_sha256"]}
    if target.exists():
        old = json.loads(target.read_text())
        if any(old.get(k) != v for k, v in identity.items()):
            raise ValueError("Saved review belongs to different inputs")
        if old["status"] == "started":
            old.update(status="interrupted", usage_unknown=bool(old["provider_attempts"]))
            write_json(target, old)
        return old
    row = {
        **identity,
        "status": "started",
        "provider_attempts": 0,
        "usage": None,
        "usage_unknown": False,
        "human_reviewed": False,
    }
    write_json(target, row)
    started = time.monotonic()

    def create(**kwargs):
        row.update(provider_attempts=row["provider_attempts"] + 1, usage_unknown=True)
        write_json(target, row)
        return client.chat.completions.create(**kwargs)

    counted = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    try:
        if not packet["answer"].strip():
            review = (
                review_unified_testset.empty_visual_review(packet) if task["requires_visual"] else empty_answer_review(packet)
            )
            diagnostics = {"usage": None}
        else:
            judge = indexed_visual_review.judge_visual_indexed if task["requires_visual"] else indexed_answer_review.judge_indexed
            review, diagnostics = judge(packet, counted)
        row.update(status="ok", review=review, diagnostics=diagnostics, usage=diagnostics["usage"])
    except Exception as exc:  # noqa: BLE001 - keep safe error types and application-controlled diagnostics
        row.update(status="failed", error_type=type(exc).__name__)
        if isinstance(exc, JudgeResponseError):
            row.update(diagnostics=exc.diagnostics, usage=exc.diagnostics.get("usage"))
        if isinstance(exc, RateLimitError):
            row["retry_at_unix"] = time.time() + research._retry_delay(exc, 0)[0]
    row.update(elapsed_seconds=time.monotonic() - started, usage_unknown=bool(row["provider_attempts"]) and row["usage"] is None)
    write_json(target, row)
    return row


def validate_run(dataset, run):
    """Refuse partial/changed generation before constructing any provider client."""
    config = json.loads((run / "config.json").read_text())
    tasks = load_jsonl(dataset / "test.jsonl")
    if len(tasks) != 200 or len({t["task_id"] for t in tasks}) != 200 or any(t["split"] != "test" for t in tasks):
        raise ValueError("Expected all200 unique test tasks")
    manifest = json.loads((dataset / "manifest.json").read_text())
    task_sha = hashlib.sha256((dataset / "test.jsonl").read_bytes()).hexdigest()
    if task_sha != manifest["tasks_sha256"] or manifest["unique_scenarios"] != 240:
        raise ValueError("Published dataset changed")
    if not config["files_sha256"]:
        raise ValueError("Generation source/input pins required")
    for path, expected in config["files_sha256"].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError("Generation source/input changed")
    pins = {Path(path).resolve(): expected for path, expected in config["files_sha256"].items()}
    if pins.get((dataset / "test.jsonl").resolve()) != task_sha:
        raise ValueError("Published tasks are not pinned by generation")
    if config["arm"] != "single_agent":
        raise ValueError("This entry requires a complete200 single-agent run")
    records = []
    for task in tasks:
        record = json.loads((run / (fingerprint(task["task_id"])[:24] + ".json")).read_text())
        if record.get("complete") is not True or record["task_id"] != task["task_id"]:
            raise ValueError("Generation incomplete or task mismatch; do not restart it here")
        records.append(record)
    root = Path(config["index"])
    if (root / "CURRENT").read_text().strip() != config["index_generation"]:
        raise ValueError("Index changed since generation")
    generation = root / "generations" / config["index_generation"]
    if json.loads((generation / "manifest.json").read_text()) != config["index_manifest"]:
        raise ValueError("Index manifest changed")
    for name, field in (("chunks.sqlite3", "metadata_sha256"), ("vectors.faiss", "index_sha256")):
        if hashlib.sha256((generation / name).read_bytes()).hexdigest() != config["index_manifest"][field]:
            raise ValueError("Frozen index content changed")
    if hashlib.sha256((root / "visuals/catalog.json").read_bytes()).hexdigest() != config["visual_catalog_sha256"]:
        raise ValueError("Visual source catalog changed")
    return config, tasks, records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/segmentation_test_v2"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shell-config", type=Path)
    parser.add_argument("--pause", type=float, default=2)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)
    if not 0 <= args.pause <= 60:
        raise ValueError("Pause must be0..60 seconds")
    config, tasks, records = validate_run(args.dataset, args.run)
    if args.plan_only:
        print(json.dumps({"expected_tasks": len(tasks), "complete_predictions": len(records), "provider_attempts": 0}))
        return
    identity = {
        "generation_config_sha256": fingerprint(config),
        "text_model": "deepseek-chat",
        "vision_model": "qwen3.8-27b",
        "protocol": "source-indexed-text-and-images-v1",
        "expected_tasks": 200,
        "independent_human_review": False,
        "sources_sha256": {
            str(Path(p).resolve()): hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for p in (
                __file__,
                documents.__file__,
                evaluation.__file__,
                index.__file__,
                visual.__file__,
                research.__file__,
                indexed_answer_review.__file__,
                indexed_visual_review.__file__,
                evaluate_visual_tasks.__file__,
                review_unified_testset.__file__,
                empty_answer_review.__code__.co_filename,
                configuration.__code__.co_filename,
            )
        },
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        config_path = args.output / "config.json"
        if config_path.exists() and json.loads(config_path.read_text()) != identity:
            raise ValueError("Review configuration changed")
        write_json(config_path, identity)
        values = configuration(args.shell_config)
        if urlparse(values["SJTU_BASE_URL"]).hostname != "models.sjtu.edu.cn":
            raise ValueError("Only the authorized SJTU endpoint is allowed")
        kb = index.KnowledgeBase(
            Path(config["index"]), SimpleNamespace(fingerprint=config["index_manifest"]["embedding_fingerprint"])
        )
        store = visual.VisualStore(Path(config["index"]) / "visuals")
        saved = []
        with OpenAI(api_key=values["SJTU_API_KEY"], base_url=values["SJTU_BASE_URL"], timeout=60, max_retries=0) as client:
            for task, record in zip(tasks, records):
                row = process_one(task, record, kb, store, client, args.output)
                saved.append(row)
                write_json(
                    args.output / "progress.json",
                    {
                        "expected_tasks": 200,
                        "saved_reviews": len(saved),
                        "validated": sum(r["status"] == "ok" for r in saved),
                        "provider_attempts": sum(r["provider_attempts"] for r in saved),
                        "usage_unknown": sum(r["usage_unknown"] for r in saved),
                    },
                )
                print(json.dumps({"task_id": task["task_id"], "review_status": row["status"]}), flush=True)
                while row.get("retry_at_unix", 0) > time.time():
                    time.sleep(min(10, row["retry_at_unix"] - time.time()))
                time.sleep(args.pause)


if __name__ == "__main__":
    main()
