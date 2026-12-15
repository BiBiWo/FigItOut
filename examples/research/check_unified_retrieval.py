"""Evaluate the 120 positive text tasks locally, independently of API availability.

This fixed component probe joins original user questions as its query. It does
not use reference answers, gold passages or LLM rewrites to construct the query.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import time
from pathlib import Path

from corecoder.rag.config import make_embedder, make_reranker
from corecoder.rag.evaluation import fingerprint, load_jsonl, retrieval_metrics, write_json
from corecoder.rag.index import KnowledgeBase
from corecoder.rag.team import _ScopedKnowledgeBase
from examples.research.build_unified_testset import file_hash
from examples.research.run_unified_testset import snapshot
from examples.research.summarize_unified_testset import mean


def run_retrieval(tasks, kb, output):
    path = output / "results.json"
    rows = json.loads(path.read_text())["rows"] if path.exists() else []
    expected = {t["task_id"]: fingerprint(t) for t in tasks}
    if len({r["task_id"] for r in rows}) != len(rows) or any(expected.get(r["task_id"]) != r["task_sha256"] for r in rows):
        raise ValueError("Saved retrieval tasks changed or duplicated")
    done = {r["task_id"] for r in rows}
    for task in tasks:
        if task["task_id"] in done:
            continue
        query = "\n".join(t["content"] for t in task["turns"])
        started = time.monotonic()
        row = {"task_id": task["task_id"], "task_sha256": fingerprint(task), "query": query, "language": task["language"]}
        try:
            hits = _ScopedKnowledgeBase(kb, task["doc_ids"]).search(query, top_k=5)
            row.update(status="ok", result_ids=[h["chunk_id"] for h in hits])
        except Exception as exc:  # noqa: BLE001 - preserve local execution failures
            row.update(status="error", error_type=type(exc).__name__, result_ids=[])
        gold = {(e["doc_id"], e["paragraph_id"]) for e in task["gold_evidence"]}
        row["metrics"] = retrieval_metrics(gold, row["result_ids"], row["result_ids"], kb._by_id)
        row["metrics"]["complete_evidence_at_5"] = int(row["metrics"]["recall_at_5"] == 1)
        row["elapsed_seconds"] = time.monotonic() - started
        rows.append(row)
        write_json(path, {"expected": len(tasks), "completed": len(rows), "rows": rows})
        print(json.dumps({"completed": len(rows), "task_id": task["task_id"], "status": row["status"]}), flush=True)
    report = {
        "scope": "local_fixed_retrieval_original_user_history_not_agent_or_NLU",
        "complete": len(rows) == len(tasks),
        "expected": len(tasks),
        "completed": len(rows),
        "provider_attempts": 0,
        "source_scope": "Declared selected papers; same per-paper search and rank interleaving as the production scoped wrapper.",
        "metrics": {k: mean(r["metrics"][k] for r in rows) for k in ("hit_at_5", "recall_at_5", "complete_evidence_at_5")},
        "by_language": {
            language: {k: mean(r["metrics"][k] for r in rows if r["language"] == language) for k in ("hit_at_5", "recall_at_5")}
            for language in sorted({t["language"] for t in tasks})
        },
        "failures": [r["task_id"] for r in rows if r["status"] != "ok"],
        "caveats": [
            "English BGE and Cross-Encoder receive original questions; Chinese results are not an LLM English-rewrite result.",
            "Queries use original user turns only; selected-paper scope is declared input, not inferred scope accuracy.",
            "Inherited overinclusive gold paragraphs remain unchanged; see dataset quality adjudication candidates.",
        ],
    }
    write_json(output / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/segmentation_test_v2"))
    parser.add_argument("--index", type=Path, default=Path(".evidencedesk/segmentation-index-expanded-v2"))
    parser.add_argument("--output", type=Path, default=Path(".evidencedesk/unified-test-v2/local-retrieval"))
    args = parser.parse_args()
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    if file_hash(args.dataset / "test.jsonl") != manifest["tasks_sha256"]:
        raise ValueError("Published tasks changed")
    tasks = load_jsonl(args.dataset / "test.jsonl")
    ids = json.loads((args.dataset / "component_views.json").read_text())["views"]["text_retrieval"]
    selected = [t for t in tasks if t["task_id"] in ids]
    if len(selected) != 120 or any(t["split"] != "test" or t["unanswerable"] or t["requires_visual"] for t in selected):
        raise ValueError("Expected 120 published positive text tasks")
    frozen = snapshot(args.dataset, args.index, "local_retrieval", 0)
    config = {k: frozen[k] for k in ("files_sha256", "index", "index_generation", "index_manifest")}
    config.update(script_sha256=file_hash(__file__), query_policy="joined_original_user_turns", provider_attempts=0)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        config_path = args.output / "config.json"
        if config_path.exists() and json.loads(config_path.read_text()) != config:
            raise ValueError("Retrieval configuration changed")
        write_json(config_path, config)
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        values = {
            "EVIDENCEDESK_CPU_THREADS": "2",
            "EVIDENCEDESK_LOCAL_MODEL": "BAAI/bge-small-en-v1.5",
            "EVIDENCEDESK_LOCAL_REVISION": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        }
        kb = KnowledgeBase(args.index, make_embedder(values), reranker=make_reranker({}, args.index), rerank_candidates=20)
        if kb.reranker is None:
            raise ValueError("Published Cross-Encoder is required")
        run_retrieval(selected, kb, args.output)


if __name__ == "__main__":
    main()
