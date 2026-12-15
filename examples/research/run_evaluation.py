"""Snapshot-bound, resumable text experiments; labels never enter model prompts.

Run from the repository root. The CLI uses a POSIX lock to prevent two local
processes from executing the same jobs. Interrupted in-flight jobs are retained
as failures, never silently retried (especially on holdout).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path
from urllib.parse import urlparse

from corecoder.rag.evaluation import fingerprint, load_jsonl, write_json, write_jsonl
from corecoder.rag.research import ResearchRunner
from corecoder.rag.team import TeamResearchRunner, _ScopedKnowledgeBase

ARMS = ("fixed_rag", "single_agent", "multi_agent")
USAGE_KEYS = (
    "model_calls",
    "provider_attempts",
    "tool_calls",
    "prompt_tokens",
    "completion_tokens",
    "accounted_tokens",
    "unreported_calls",
)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_config(index, pause=6):
    if not 0 <= pause <= 60:
        raise ValueError("pause must be between zero and 60 seconds")
    generation = (index / "CURRENT").read_text().strip()
    manifest_path = index / "generations" / generation / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    profile = manifest.get("retrieval_profile", {})
    files = sorted(Path("corecoder").rglob("*.py")) + [Path(__file__).resolve().relative_to(Path.cwd())]
    files += [Path("eval/segmentation_protocol_v1.json"), Path("data/segmentation_v1/corpus/papers.json")]
    files += [Path(f"data/segmentation_v1/eval/{split}.jsonl") for split in ("dev", "holdout")]
    return {
        "version": "segmentation-text-e2e-v1",
        "stage": "development",
        "index": str(index),
        "index_manifest": manifest,
        "embedding": {
            "model": "BAAI/bge-small-en-v1.5",
            "revision": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
            "cpu_threads": 4,
        },
        "reranking": {
            "model": profile.get("default_reranker"),
            "revision": profile.get("default_reranker_revision"),
            "candidates": 20,
        },
        "files_sha256": {str(path): file_hash(path) for path in files},
        "task_paths": {s: f"data/segmentation_v1/eval/{s}.jsonl" for s in ("dev", "holdout")},
        "generation": {"provider": "SJTU", "model": "qwen", "host": "models.sjtu.edu.cn", "request_timeout": 30},
        "limits_per_turn": {
            "max_calls": 20,
            "max_rounds": 10,
            "max_tool_calls": 36,
            "max_seconds": 180,
            "max_total_tokens": 100000,
            "max_output_tokens": 1200,
            "top_k": 5,
        },
        "features": {"query_rewrite": True, "citation_repair": True, "memory_enabled": False},
        "execution": {"pause_between_jobs_seconds": pause},
        "arms": list(ARMS),
        "multi_agent_scope": "Exactly two-paper cross_document tasks only; four independent roles; no shared history or global NLU. Compare against matching fixed/single tasks separately.",
        "multi_agent_retrieval_metrics": "Not comparable to one first search; omitted. Worker queries and verifier reads remain in raw role traces.",
        "multi_turn": "Execute every original user turn with generated history; no reference assistant injection. Limits reset per turn, usage summed per task.",
        "failed_runs": "Retain failures and incomplete jobs; never select the best retry. Provider aliases/default temperature may change remotely.",
    }


def validate_snapshot(config, split):
    if config.get("version") != "segmentation-text-e2e-v1" or config.get("arms") != list(ARMS):
        raise ValueError("Unknown experiment configuration")
    if split == "holdout":
        freeze = config.get("freeze_evidence", {})
        if config.get("stage") != "frozen" or not freeze.get("path") or file_hash(freeze["path"]) != freeze.get("sha256"):
            raise ValueError("Holdout requires a frozen configuration and unchanged development-selection evidence")
    elif split != "dev":
        raise ValueError("Unknown split")
    for path, expected in config["files_sha256"].items():
        if file_hash(path) != expected:
            raise ValueError(f"Frozen input or source changed: {path}")
    root = Path(config["index"])
    generation = (root / "CURRENT").read_text().strip()
    if json.loads((root / "generations" / generation / "manifest.json").read_text()) != config["index_manifest"]:
        raise ValueError("Index generation changed after configuration snapshot")
    tasks = load_jsonl(config["task_paths"][split])
    if not tasks or any(t.get("split") != split for t in tasks):
        raise ValueError("Task split does not match requested experiment")
    if len({t["task_id"] for t in tasks}) != len(tasks):
        raise ValueError("Duplicate task IDs")
    for task in tasks:
        turns = task.get("turns", [])
        if not turns or any(t.get("role") != "user" for t in turns) or turns[-1]["content"] != task["question"]:
            raise ValueError("Only original user turns are permitted; no reference assistant history")
    return tasks


def jobs_for(tasks):
    return [
        (task, arm)
        for task in tasks
        if task.get("score_eligible", True)
        for arm in ARMS
        if arm != "multi_agent" or (task["task_type"] == "cross_document" and len(task["doc_ids"]) == 2)
    ]


def aggregate_usage(turns):
    return {
        **{key: sum(t["result"].get("usage", {}).get(key, 0) for t in turns) for key in USAGE_KEYS},
        "estimated_cost": None,
        "cost_scope": "all_executed_user_turns_generation_only",
    }


def resolve_pause(config, requested=None):
    expected = config.get("execution", {}).get("pause_between_jobs_seconds", 6)
    if not 0 <= expected <= 60 or (requested is not None and requested != expected):
        raise ValueError("Pacing differs from snapshot; create a new development configuration")
    return expected


def failure_result(reason):
    return {"status": "error", "stop_reason": reason, "answer": "", "citations": [], "trace": [], "usage": {}}


def run_jobs(tasks, config, kb, llm_factory, directory, split, *, max_jobs=None, pause=6):
    if split == "holdout" and max_jobs is not None:
        raise ValueError("Holdout cannot be truncated for tuning")
    if max_jobs is not None and (type(max_jobs) is not int or max_jobs < 1):
        raise ValueError("max_jobs must be positive")
    if not 0 <= pause <= 60:
        raise ValueError("pause must be between zero and 60 seconds")
    if "execution" in config:
        resolve_pause(config, pause)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    jobs = jobs_for(tasks)
    identity = {
        "config_sha256": fingerprint(config),
        "split": split,
        "tasks_sha256": fingerprint(tasks),
        "expected_jobs": [[t["task_id"], arm] for t, arm in jobs],
        "pause_between_jobs_seconds": pause,
    }
    meta = directory / "run.json"
    if meta.exists() and json.loads(meta.read_text()) != identity:
        raise ValueError("Existing output belongs to a different configuration, split or task set")
    write_json(meta, identity)
    attempted = 0
    for task, arm in jobs:
        path = directory / (fingerprint([task["task_id"], arm])[:24] + ".json")
        if path.exists():
            previous = json.loads(path.read_text())
            if not previous["complete"]:
                previous.update(complete=True, inflight_usage_unknown=True, result=failure_result("interrupted_inflight_job"))
                previous["result"]["usage"] = aggregate_usage(previous["turn_results"])
                write_json(path, previous)
            continue
        if max_jobs is not None and attempted >= max_jobs:
            break
        if attempted:
            time.sleep(pause)
        record = {
            "task_id": task["task_id"],
            "arm": arm,
            "complete": False,
            "turn_results": [],
            "prior_read_ids": [],
            "prior_search_ids": [],
        }
        # Reserve before constructing any client: after a crash, never silently repeat an in-flight request.
        write_json(path, record)
        started = time.monotonic()
        try:
            limits = dict(config["limits_per_turn"])
            if arm == "multi_agent":
                team_limits = {k: v for k, v in limits.items() if k != "max_rounds"}
                result = TeamResearchRunner(
                    kb, llm_factory, citation_repair=config["features"]["citation_repair"], **team_limits
                ).run(task["question"], task["doc_ids"])
                # Only the verifier's reads may support the final answer; workers remain inspectable in roles.
                verifier = result.get("roles", {}).get("verifier", {})
                result["team_trace"] = result["trace"]
                result["trace"] = [
                    e for e in verifier.get("trace", []) if e.get("tool") in {"read_section", "get_neighbor_chunks"}
                ]
                result["trace_scope"] = "final_verifier_reads_only; complete role traces in roles"
                record.update(first_search_ids=None, all_search_ids=None)
                record["turn_results"].append({"question": task["question"], "result": result})
            else:
                scoped = _ScopedKnowledgeBase(kb, task["doc_ids"])
                runner = ResearchRunner(
                    scoped,
                    llm_factory(),
                    mode="fixed" if arm == "fixed_rag" else "agent",
                    doc_id=task["doc_ids"][0] if len(task["doc_ids"]) == 1 else None,
                    **config["features"],
                    **limits,
                )
                for index, turn in enumerate(task["turns"]):
                    if index == len(task["turns"]) - 1:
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
                runner.save(path.with_suffix(".session.json"))
            record["result"] = copy.deepcopy(record["turn_results"][-1]["result"])
        except Exception as exc:  # noqa: BLE001 - persist failures without provider bodies or secrets
            record["result"] = failure_result(type(exc).__name__)
        record["result"]["usage"] = aggregate_usage(record["turn_results"])
        record.update(complete=True, elapsed_seconds=time.monotonic() - started)
        write_json(path, record)
        attempted += 1
        print(json.dumps({"task_id": task["task_id"], "arm": arm, "status": record["result"]["status"]}), flush=True)
    predictions = []
    for task, arm in jobs:
        path = directory / (fingerprint([task["task_id"], arm])[:24] + ".json")
        if path.exists():
            predictions.append(json.loads(path.read_text()))
    write_jsonl(directory / "predictions.jsonl", predictions)
    progress = {
        **identity,
        "saved_jobs": len(predictions),
        "complete_predictions": len(predictions) == len(jobs),
        "answer_reviews_complete": False,
        "provider_attempts": sum(p["result"]["usage"].get("provider_attempts", 0) for p in predictions),
    }
    write_json(directory / "progress.json", progress)
    return predictions


def freeze_config(config, dev_directory, review_report):
    meta = json.loads((dev_directory / "run.json").read_text())
    predictions = load_jsonl(dev_directory / "predictions.jsonl")
    report = json.loads(review_report.read_text())
    tasks = load_jsonl(config["task_paths"]["dev"])
    expected = {(t["task_id"], arm) for t, arm in jobs_for(tasks)}
    actual = {(p["task_id"], p["arm"]) for p in predictions if p.get("complete")}
    if (
        meta["split"] != "dev"
        or meta["config_sha256"] != fingerprint(config)
        or meta.get("tasks_sha256") != fingerprint(tasks)
        or ("execution" in config and meta.get("pause_between_jobs_seconds") != resolve_pause(config))
        or {tuple(j) for j in meta["expected_jobs"]} != expected
        or actual != expected
        or len(predictions) != len(expected)
    ):
        raise ValueError("Freeze requires the complete matching development run")
    if report.get("source_predictions_sha256") != fingerprint(predictions):
        raise ValueError("Development review belongs to other predictions")
    rows = report.get("rows", [])
    if (
        len(rows) != len(expected)
        or {(r["task_id"], r["arm"]) for r in rows} != expected
        or not all(r.get("metrics", {}).get("reviewed") is True for r in rows)
    ):
        raise ValueError("Development review must cover every actual prediction")
    if set(report.get("arms", {})) != set(ARMS) or not all(
        arm.get("complete_predictions") and arm.get("complete_answer_review") for arm in report["arms"].values()
    ):
        raise ValueError("Every development arm must have complete predictions and answer reviews before freezing")
    frozen = copy.deepcopy(config)
    frozen.update(stage="frozen", freeze_evidence={"path": str(review_report), "sha256": file_hash(review_report)})
    return frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--index", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--pause", type=float, default=6)
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--config", type=Path, required=True)
    freeze.add_argument("--dev-run", type=Path, required=True)
    freeze.add_argument("--review-report", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    run = sub.add_parser("run")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--split", choices=("dev", "holdout"), required=True)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--shell-config", type=Path)
    run.add_argument("--max-jobs", type=int)
    run.add_argument("--pause", type=float)
    args = parser.parse_args()
    if args.command == "prepare":
        if args.output.exists():
            raise ValueError("Do not overwrite an existing experiment snapshot")
        write_json(args.output, prepare_config(args.index, args.pause))
        return
    config = json.loads(args.config.read_text())
    if args.command == "freeze":
        validate_snapshot(config, "dev")
        if args.output.exists():
            raise ValueError("Do not overwrite an existing frozen snapshot")
        write_json(args.output, freeze_config(config, args.dev_run, args.review_report))
        return
    tasks = validate_snapshot(config, args.split)
    pause = resolve_pause(config, args.pause)
    if args.split == "holdout" and args.max_jobs is not None:
        raise ValueError("Holdout cannot be truncated for tuning")
    from corecoder.rag.config import ResearchConfig, configuration, make_embedder
    from corecoder.rag.index import KnowledgeBase

    values = configuration(args.shell_config)
    if urlparse(values["SJTU_BASE_URL"]).hostname != config["generation"]["host"]:
        raise ValueError("Generation endpoint differs from the authorized SJTU snapshot")
    model = ResearchConfig(
        config["generation"]["model"],
        values["SJTU_API_KEY"],
        values["SJTU_BASE_URL"],
        timeout=config["generation"]["request_timeout"],
        max_output_tokens=config["limits_per_turn"]["max_output_tokens"],
    )
    embedding_values = {
        **values,
        "EVIDENCEDESK_LOCAL_MODEL": config["embedding"]["model"],
        "EVIDENCEDESK_LOCAL_REVISION": config["embedding"]["revision"],
        "EVIDENCEDESK_CPU_THREADS": str(config["embedding"]["cpu_threads"]),
    }
    reranker = None
    if config["reranking"]["model"] is not None:
        from corecoder.rag.reranking import CrossEncoderReranker

        reranker = CrossEncoderReranker(config["reranking"]["model"], config["reranking"]["revision"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    import fcntl

    with (args.output_dir / ".lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        kb = KnowledgeBase(
            Path(config["index"]),
            make_embedder(embedding_values),
            reranker=reranker,
            rerank_candidates=config["reranking"]["candidates"],
        )
        run_jobs(tasks, config, kb, model.make_llm, args.output_dir, args.split, max_jobs=args.max_jobs, pause=pause)


if __name__ == "__main__":
    main()
