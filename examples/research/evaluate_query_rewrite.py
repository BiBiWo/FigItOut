"""Development-only retrieval probe: last question, concatenated user history, and NLU.

Does not generate final answers, evaluate holdout tasks, or send gold labels to a model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from corecoder.rag.config import ResearchConfig, configuration, make_embedder
from corecoder.rag.evaluation import load_jsonl, retrieval_metrics, write_json
from corecoder.rag.index import KnowledgeBase
from corecoder.rag.nlu import interpret_query
from corecoder.rag.research import ResearchRunner
from corecoder.rag.team import _ScopedKnowledgeBase


def select_tasks(path, summary_only=False):
    tasks = load_jsonl(path)
    if any(t.get("split") != "dev" for t in tasks):
        raise ValueError("This probe accepts development tasks only; holdout predictions are forbidden")
    result = []
    selection = [("multi_turn", 4)] if summary_only else [("single_paper", 5), ("cross_document", 3), ("multi_turn", 4)]
    for kind, count in selection:
        result += [t for t in tasks if t["task_type"] == kind and t["score_eligible"] and not t["unanswerable"]][:count]
    return result


def run_probe(kb, config, tasks, output, pause_seconds=6):
    chunks = {r["chunk_id"]: r for r in kb._chunks}
    records = []
    nlu_hash = hashlib.sha256(Path(__file__).parents[2].joinpath("corecoder/rag/nlu.py").read_bytes()).hexdigest()
    for task in tasks:
        if records:
            time.sleep(pause_seconds)
        print(json.dumps({"task_id": task["task_id"], "status": "started"}), flush=True)
        runner = ResearchRunner(
            kb,
            config.make_llm(),
            doc_id=task["doc_ids"][0] if len(task["doc_ids"]) == 1 else None,
            query_rewrite=True,
            max_calls=3,
            max_seconds=100,
            max_total_tokens=20000,
            max_output_tokens=900,
        )
        runner.agent.messages = [dict(t) for t in task["turns"][:-1] if t["role"] == "user"]
        runner._started = time.monotonic()
        runner._deadline = runner._started + runner.max_seconds
        runner.usage = {
            "model_calls": 0,
            "tool_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "provider_attempts": 0,
            "accounted_tokens": 0,
            "unreported_calls": 0,
            "estimated_cost": None,
            "currency": "USD",
        }
        record = {"task_id": task["task_id"], "task_type": task["task_type"], "metrics": {}, "model_error": None}
        try:
            plan = interpret_query(runner, task["question"])
            record["query_plan"] = plan
        except Exception as e:  # noqa: BLE001 - retain failed requests without provider bodies
            plan = None
            record["model_error"] = type(e).__name__
        scoped = _ScopedKnowledgeBase(kb, task["doc_ids"])
        history = "\n".join(t["content"] for t in task["turns"] if t["role"] == "user")
        queries = {
            "last_question": task["question"],
            "history_concat": history,
            "nlu_history": plan["search_queries"][0] if plan and plan["search_queries"] else None,
        }
        gold = {(e["doc_id"], e["paragraph_id"]) for e in task["gold_evidence"]}
        for arm, query in queries.items():
            ids = [r["chunk_id"] for r in scoped.search(query, top_k=5)] if query else []
            record["metrics"][arm] = {"query": query, "ids": ids, **retrieval_metrics(gold, ids, ids, chunks)}
        record.update(usage=runner.usage, trace=runner.trace, elapsed_seconds=time.monotonic() - runner._started)
        records.append(record)
        aggregates = {}
        for arm in queries:
            aggregates[arm] = {
                key: sum(r["metrics"][arm][key] for r in records) / len(records) for key in ["hit_at_5", "recall_at_5"]
            }
        report = {
            "protocol": "query-rewrite-development-probe-v1",
            "model": config.model,
            "records": records,
            "aggregates": aggregates,
            "source_queries_include_only_user_history": True,
            "same_retrieval_scope_all_arms": True,
            "independent_samples": False,
            "holdout_run": False,
            "task_ids": [t["task_id"] for t in tasks],
            "total_provider_attempts": sum(r["usage"]["provider_attempts"] for r in records),
            "nlu_source_sha256": nlu_hash,
        }
        write_json(output, report)
        print(
            json.dumps(
                {
                    "task_id": task["task_id"],
                    "metrics": {k: {m: record["metrics"][k][m] for m in ["hit_at_5", "recall_at_5"]} for k in queries},
                    "calls": runner.usage["model_calls"],
                }
            ),
            flush=True,
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, default=Path("data/segmentation_v1/eval/dev.jsonl"))
    parser.add_argument("--index", type=Path, default=Path(".evidencedesk/segmentation-index-base"))
    parser.add_argument("--output", type=Path, default=Path("reports/query_rewrite_probe_v1.json"))
    parser.add_argument("--shell-config", type=Path)
    parser.add_argument("--pause", type=float, default=6)
    parser.add_argument("--summary-only", action="store_true", help="仅探测开发集4个多轮末轮汇总；用户历史不含参考回答")
    args = parser.parse_args()
    tasks = select_tasks(args.tasks, args.summary_only)
    if not tasks:
        raise ValueError("No eligible development tasks")
    values = configuration(args.shell_config)
    kb = KnowledgeBase(args.index, make_embedder(values))
    config = ResearchConfig("qwen", values["SJTU_API_KEY"], values["SJTU_BASE_URL"])
    if not 0 <= args.pause <= 60:
        raise ValueError("Pause must be between 0 and 60 seconds")
    result = run_probe(kb, config, tasks, args.output, args.pause)
    print(json.dumps(result["aggregates"]))


if __name__ == "__main__":
    main()
