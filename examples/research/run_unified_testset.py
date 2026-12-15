"""Run the source-pinned all-test suite; no gold is supplied to generation.

Each scenario is reserved before its first request. Interrupted attempts remain
failures; resuming does not silently select a successful retry. Use another run
directory to compare a changed configuration.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import json
import os
import time
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlparse

from corecoder.rag.config import ResearchConfig, configuration, make_embedder, make_reranker
from corecoder.rag.evaluation import fingerprint, load_jsonl, review_packet, write_json, write_jsonl
from corecoder.rag.index import KnowledgeBase
from corecoder.rag.research import ResearchRunner
from corecoder.rag.team import _ScopedKnowledgeBase
from corecoder.rag.visual import VisualStore
from examples.research.build_unified_testset import file_hash
from examples.research.evaluate_visual_tasks import packet_for
from examples.research.run_evaluation import aggregate_usage, failure_result


def snapshot(dataset, index, arm, pause):
    files = [dataset / name for name in ("test.jsonl", "boundary.jsonl", "component_views.json", "manifest.json")]
    files += [p for p in Path("corecoder").rglob("*.py")]
    files += [
        Path(__file__),
        Path("examples/research/build_unified_testset.py"),
        Path("examples/research/evaluate_visual_tasks.py"),
        Path("examples/research/run_evaluation.py"),
    ]
    generation = (index / "CURRENT").read_text().strip()
    manifest = json.loads((index / "generations" / generation / "manifest.json").read_text())
    return {
        "protocol": "unified-segmentation-test-v2",
        "split": "test",
        "independent_blind_test": False,
        "files_sha256": {str(p): file_hash(p) for p in sorted(files)},
        "index": str(index),
        "index_generation": generation,
        "index_manifest": manifest,
        "visual_catalog_sha256": file_hash(index / "visuals/catalog.json"),
        "arm": arm,
        "pause": pause,
        "generation_model": "qwen",
        "vision_model": "qwen3.8-27b",
        "features": {"query_rewrite": True, "citation_repair": True, "memory_enabled": False},
        "limits": {
            "max_calls": 20,
            "max_rounds": 12,
            "max_tool_calls": 36,
            "max_seconds": 300,
            "max_total_tokens": 120000,
            "max_output_tokens": 2048,
            "top_k": 5,
        },
        "source_scope": "Task document scope is the supplied library/UI selection, never retrieved gold paragraphs.",
        "visual_metric_scope": "A source page covering the target counts as source recall, not fine localization.",
        "memory_scope": "Conversation history retained; no cross-task long-term memory or label persistence.",
        "fixed_visual_comparison": "Not run: fixed baseline is text-only; no claim of visual arm improvement.",
    }


def run_suite(tasks, config, kb, store, factory, factories, directory, max_tasks=None):
    directory.mkdir(parents=True, exist_ok=True)
    config_path = directory / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Configuration/source changed; use a new run directory")
    write_json(config_path, config)
    selected = [t for t in tasks if config["arm"] == "single_agent" or not t["requires_visual"]]
    attempted = 0
    for task in selected:
        path = directory / (fingerprint(task["task_id"])[:24] + ".json")
        if path.exists():
            record = json.loads(path.read_text())
            if not record["complete"]:
                record.update(complete=True, inflight_usage_unknown=True, result=failure_result("interrupted_inflight_job"))
                record["result"]["usage"] = aggregate_usage(record["turn_results"])
                write_json(path, record)
            continue
        if max_tasks is not None and attempted >= max_tasks:
            break
        if attempted:
            time.sleep(config["pause"])
        record = {
            "task_id": task["task_id"],
            "arm": config["arm"],
            "complete": False,
            "turn_results": [],
            "prior_read_ids": [],
            "prior_search_ids": [],
        }
        write_json(path, record)
        started = time.monotonic()
        runner = None
        try:
            scoped = _ScopedKnowledgeBase(kb, task["doc_ids"])
            runner = ResearchRunner(
                scoped,
                factory(),
                mode="agent" if config["arm"] == "single_agent" else "fixed",
                doc_id=task["doc_ids"][0] if len(task["doc_ids"]) == 1 else None,
                visual_store=store if task["requires_visual"] else None,
                model_factories=factories,
                **config["features"],
                **config["limits"],
            )
            for n, turn in enumerate(task["turns"]):
                if n == len(task["turns"]) - 1:
                    record["prior_read_ids"] = list(runner.evidence)
                    record["prior_search_ids"] = list(
                        dict.fromkeys(
                            cid
                            for previous in record["turn_results"]
                            for event in previous["result"].get("trace", [])
                            if event.get("event") == "tool_end" and event.get("tool") == "search_documents"
                            for cid in event.get("result_ids", [])
                        )
                    )
                result = runner.run(turn["content"])
                record["turn_results"].append({"question": turn["content"], "result": result})
                write_json(path, record)
            record["result"] = copy.deepcopy(record["turn_results"][-1]["result"])
            record["result"]["usage"] = aggregate_usage(record["turn_results"])
            record["packet"] = (
                packet_for(task, record["result"], runner, store, kb)
                if task["requires_visual"]
                else review_packet(task, record, kb._by_id)
            )
            runner.save(path.with_suffix(".session.json"))
        except Exception as exc:  # noqa: BLE001 - never persist provider error bodies/secrets
            if "result" not in record:
                record["result"] = failure_result(type(exc).__name__)
            else:
                record["export_error"] = type(exc).__name__
            record["result"]["usage"] = aggregate_usage(record["turn_results"])
        record.update(complete=True, elapsed_seconds=time.monotonic() - started)
        write_json(path, record)
        attempted += 1
        print(
            json.dumps(
                {
                    "task_id": task["task_id"],
                    "arm": config["arm"],
                    "status": record["result"]["status"],
                    "provider_attempts": record["result"]["usage"].get("provider_attempts", 0),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        records = [
            json.loads(p.read_text()) for t in selected if (p := directory / (fingerprint(t["task_id"])[:24] + ".json")).exists()
        ]
        write_json(
            directory / "progress.json",
            {
                "expected_tasks": len(selected),
                "saved_tasks": len(records),
                "completed_tasks": sum(r["complete"] for r in records),
                "answer_reviews_complete": False,
                "provider_attempts": sum(r.get("result", {}).get("usage", {}).get("provider_attempts", 0) for r in records),
            },
        )
    records = [
        json.loads(p.read_text()) for t in selected if (p := directory / (fingerprint(t["task_id"])[:24] + ".json")).exists()
    ]
    write_jsonl(directory / "predictions.jsonl", records)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/segmentation_test_v2"))
    parser.add_argument("--index", type=Path, default=Path(".evidencedesk/segmentation-index-expanded-v2"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=("single_agent", "fixed_rag"), default="single_agent")
    parser.add_argument("--shell-config", type=Path, default=Path.home() / ".bashrc")
    parser.add_argument("--pause", type=float, default=2)
    parser.add_argument("--max-tasks", type=int)
    args = parser.parse_args()
    if not 0 <= args.pause <= 60 or (args.max_tasks is not None and args.max_tasks < 1):
        raise ValueError("Invalid request bounds")
    tasks = load_jsonl(args.dataset / "test.jsonl")
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    if len(tasks) != 200 or manifest["unique_scenarios"] != 240 or any(t["split"] != "test" for t in tasks):
        raise ValueError("Unified published dataset is incomplete")
    if file_hash(args.dataset / "test.jsonl") != manifest["tasks_sha256"]:
        raise ValueError("Published tasks changed")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    values = configuration(args.shell_config)
    if urlparse(values.get("SJTU_BASE_URL", "")).hostname != "models.sjtu.edu.cn":
        raise ValueError("Only the authorized SJTU endpoint is allowed")
    values.update(
        EVIDENCEDESK_LOCAL_MODEL="BAAI/bge-small-en-v1.5",
        EVIDENCEDESK_LOCAL_REVISION="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        EVIDENCEDESK_CPU_THREADS="4",
    )
    config = snapshot(args.dataset, args.index, args.arm, args.pause)
    model = ResearchConfig("qwen", values["SJTU_API_KEY"], values["SJTU_BASE_URL"], timeout=30, max_output_tokens=2048)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        kb = KnowledgeBase(args.index, make_embedder(values), reranker=make_reranker(values, args.index), rerank_candidates=20)
        store = VisualStore(args.index / "visuals")
        factories = {"read_figure": replace(model, model=config["vision_model"]).make_llm}
        run_suite(tasks, config, kb, store, model.make_llm, factories, args.output, args.max_tasks)


if __name__ == "__main__":
    main()
