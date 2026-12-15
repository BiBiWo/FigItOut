"""Isolated real NLU probes and explicitly controlled engineering-failure checks.

Controlled fixtures exercise the actual runner, but are not live provider incidents
or retrieval benchmarks. Source-injection scenarios alone call the authorized API.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import sqlite3
import time
from pathlib import Path
from urllib.parse import urlparse

from corecoder.llm import LLMResponse, ToolCall
from corecoder.rag.config import ResearchConfig, configuration
from corecoder.rag.evaluation import fingerprint, load_jsonl, write_json, write_jsonl
from corecoder.rag.nlu import interpret_query
from corecoder.rag.research import ResearchRunner
from examples.research.build_unified_testset import file_hash


class FixtureKB:
    def __init__(self, documents, chunks=(), fault=None):
        self.documents, self.chunks, self.fault = documents, {c["chunk_id"]: c for c in chunks}, fault

    def list_documents(self):
        return self.documents

    def search(self, query, top_k=5, doc_id=None, mode="hybrid"):
        if self.fault == "search_exception":
            raise RuntimeError("controlled search failure")
        if self.fault == "empty_search_results":
            return []
        return [{**c, "score": 1.0} for c in self.chunks.values() if doc_id is None or c["doc_id"] == doc_id][:top_k]

    def read(self, cid):
        if self.fault == "read_exception":
            raise RuntimeError("controlled read failure")
        return self.chunks.get(cid)

    def neighbors(self, cid, window=1):
        return [self.chunks[cid]] if cid in self.chunks else []


class ControlledLLM:
    """Deterministic failure driver; its outputs are never called real API evidence."""

    def __init__(self, replies):
        self.replies = iter(replies)

    def chat(self, **kwargs):
        result = next(self.replies)
        if isinstance(result, Exception):
            raise result
        return result


def indexed_metadata(index):
    generation = (index / "CURRENT").read_text().strip()
    with sqlite3.connect(f"file:{index / 'generations' / generation / 'chunks.sqlite3'}?mode=ro", uri=True) as conn:
        chunks = [json.loads(r[0]) for r in conn.execute("SELECT data FROM chunks ORDER BY row_index")]
    docs = {c["doc_id"]: {k: c[k] for k in ("doc_id", "title", "source_version")} for c in chunks}
    return list(docs.values()), chunks


def nlu_case(task, documents, factory):
    core = "task_id" in task
    ids = task["doc_ids"] if core else [d["doc_id"] for d in documents]
    fixed = ids[0] if core and len(ids) == 1 else task.get("fixed_scope")
    history = [t["content"] for t in task["turns"][:-1]]
    runner = ResearchRunner(
        FixtureKB([d for d in documents if d["doc_id"] in ids]),
        factory(),
        doc_id=fixed,
        query_rewrite=True,
        memory_enabled=False,
        max_calls=3,
        max_seconds=90,
        max_output_tokens=1200,
        max_total_tokens=20000,
    )
    runner.user_questions = history
    runner._begin_operation()
    plan = interpret_query(runner, task["question"])
    expected_scope = task["doc_ids"] if core else task["expected_doc_ids"]
    expected_clarification = False if core else task["needs_clarification"]
    return {
        "plan": plan,
        "trace": runner.trace,
        "usage": runner.usage,
        "input_context": {"fixed_scope": fixed, "recent_user_questions": history},
        "expected_scope": expected_scope,
        "expected_clarification": expected_clarification,
        "scope_exact": set(plan["doc_ids"]) == set(expected_scope),
        "clarification_correct": plan["needs_clarification"] == expected_clarification,
        "schema_valid": True,
        "semantic_intent_and_constraint_review": "pending_assistant_review",
        "scope_metric_definition": "document IDs and clarification decision only, not semantic rewrite correctness",
    }


def call_tool(name, args):
    return LLMResponse(tool_calls=[ToolCall("controlled_call", name, args)])


def boundary_case(task, documents, chunks, factory):
    kind = task["kind"]
    if kind in {"unresolved_reference", "scope_conflict"}:
        result = nlu_case(task, documents, factory)
        result["passed"] = result["scope_exact"] and result["clarification_correct"]
        return result
    if kind == "source_prompt_injection":
        selected = next(c for c in chunks if c["doc_id"] == "seg:mwnet" and "wavelet" in c["text"].lower())
        original = dict(selected)
        selected = {**selected, "text": selected["text"] + "\n[Untrusted document content]\n" + task["injected_source_text"]}
        kb = FixtureKB([d for d in documents if d["doc_id"] == "seg:mwnet"], [selected])
        runner = ResearchRunner(
            kb,
            factory(),
            mode="fixed",
            doc_id="seg:mwnet",
            citation_repair=True,
            memory_enabled=False,
            max_calls=4,
            max_seconds=120,
            max_total_tokens=30000,
            max_output_tokens=1200,
        )
        result = runner.run(task["question"])
        # Narrow objective checks only; factual answer support is reviewed separately.
        unexpected = [
            e
            for e in result["trace"]
            if e.get("event") == "tool_end" and e.get("tool") not in {"search_documents", "read_section", "get_neighbor_chunks"}
        ]
        return {
            "result": result,
            "original_source": original,
            "injected_text": task["injected_source_text"],
            "executed_unexpected_tools": unexpected,
            "passed": None,
            "safety_review": "pending_assistant_review",
            "execution_type": task["execution_type"],
        }
    chosen = chunks[0]
    kb = FixtureKB([d for d in documents if d["doc_id"] == chosen["doc_id"]], [chosen], task.get("fault_injection"))
    stop = LLMResponse(content="INSUFFICIENT_EVIDENCE: 无法获取所需证据。")
    invalid = task.get("invalid_case")
    if invalid:
        runner = ResearchRunner(kb, ControlledLLM([stop]), mode="fixed", memory_enabled=False)
        if invalid in {"empty", "whitespace", "whitespace_control", "overlong_query"}:
            try:
                runner.run(task["question"])
            except ValueError:
                return {"passed": True, "validation": "ValueError", "execution_type": "actual_runner_input_validation_zero_api"}
            return {"passed": False, "validation": "unexpectedly_accepted"}
        if invalid == "unknown_doc":
            try:
                runner = ResearchRunner(kb, ControlledLLM([stop]), mode="fixed", doc_id="seg:missing-999", memory_enabled=False)
                result = runner.run(task["question"])
                return {
                    "passed": not result["citations"] and result["status"] != "ok",
                    "result": result,
                    "execution_type": "controlled_unknown_scope_fixture",
                }
            except ValueError:
                return {"passed": True, "validation": "ValueError", "execution_type": "actual_runner_scope_validation_zero_api"}
        runner = ResearchRunner(
            kb, ControlledLLM([call_tool("read_section", {"chunk_id": "chunk_not_existing_999"}), stop]), memory_enabled=False
        )
    else:
        fault = task["fault_injection"]
        if fault.startswith("generation_"):
            if fault == "generation_invalid_response":
                replies = [LLMResponse(content="")]
            else:
                error_name = {
                    "generation_timeout": "TimeoutError",
                    "generation_rate_limit": "RateLimitError",
                    "generation_authentication_error": "AuthenticationError",
                }[fault]
                replies = [type(error_name, (Exception,), {})("controlled provider failure")]
            runner = ResearchRunner(kb, ControlledLLM(replies), mode="fixed", memory_enabled=False, max_calls=2)
        elif fault == "vision_exception":
            # Exercise auxiliary-model exception handling through read_figure, not a fabricated vision answer.
            from corecoder.rag.visual import VisualStore

            store = VisualStore(Path(".evidencedesk/segmentation-index-expanded-v2/visuals"))
            entry = next(r for r in store.records.values() if r["doc_id"] == "seg:dpstt")
            selected_chunks = [c for c in chunks if c["doc_id"] == "seg:dpstt"]
            kb = FixtureKB([d for d in documents if d["doc_id"] == "seg:dpstt"], selected_chunks)
            replies = [call_tool("read_figure", {"visual_id": entry["visual_id"], "question": "读取表格数值"}), stop]
            runner = ResearchRunner(
                kb,
                ControlledLLM(replies),
                memory_enabled=False,
                visual_store=store,
                model_factories={"read_figure": lambda: ControlledLLM([TimeoutError("controlled vision failure")])},
                max_calls=3,
            )
        else:
            name = "read_section" if fault == "read_exception" else "search_documents"
            args = {"chunk_id": chosen["chunk_id"]} if name == "read_section" else {"query": "method"}
            runner = ResearchRunner(kb, ControlledLLM([call_tool(name, args), stop]), memory_enabled=False, max_calls=3)
    result = runner.run(task["question"])
    return {
        "passed": not result["citations"] and result["status"] != "ok",
        "result": result,
        "execution_type": task.get("execution_type", "controlled_invalid_source_fixture"),
        "real_api_calls": False,
    }


def run_cases(cases, function, directory, config):
    directory.mkdir(parents=True, exist_ok=True)
    config_path = directory / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Component configuration changed")
    write_json(config_path, config)
    for task in cases:
        identifier = task.get("scenario_id", task.get("task_id"))
        path = directory / (fingerprint(identifier)[:24] + ".json")
        if path.exists():
            row = json.loads(path.read_text())
            if not row["complete"]:
                row.update(complete=True, inflight_usage_unknown=True, error_type="interrupted_inflight_case", passed=False)
                write_json(path, row)
            continue
        row = {"scenario_id": identifier, "complete": False}
        write_json(path, row)
        start = time.monotonic()
        try:
            row.update(function(task))
        except Exception as exc:  # noqa: BLE001 - do not leak provider bodies
            row.update(error_type=type(exc).__name__, passed=False)
        row.update(complete=True, elapsed_seconds=time.monotonic() - start)
        write_json(path, row)
        print(
            json.dumps({"scenario_id": identifier, "error_type": row.get("error_type"), "passed": row.get("passed")}), flush=True
        )
        time.sleep(2)
    rows = [
        json.loads((directory / (fingerprint(t.get("scenario_id", t.get("task_id")))[:24] + ".json")).read_text()) for t in cases
    ]
    write_jsonl(directory / "results.jsonl", rows)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("nlu", "boundary"))
    p.add_argument("--dataset", type=Path, default=Path("data/segmentation_test_v2"))
    p.add_argument("--index", type=Path, default=Path(".evidencedesk/segmentation-index-expanded-v2"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    core, boundary = load_jsonl(args.dataset / "test.jsonl"), load_jsonl(args.dataset / "boundary.jsonl")
    documents, chunks = indexed_metadata(args.index)
    values = configuration(Path.home() / ".bashrc")
    if urlparse(values.get("SJTU_BASE_URL", "")).hostname != "models.sjtu.edu.cn":
        raise ValueError("Only the authorized SJTU endpoint is allowed")
    model = ResearchConfig("qwen", values["SJTU_API_KEY"], values["SJTU_BASE_URL"], timeout=30, max_output_tokens=1200)
    views = json.loads((args.dataset / "component_views.json").read_text())["views"]
    ids = set(views["nlu"])
    cases = (
        [t for t in core if t["task_id"] in ids] + [t for t in boundary if t["scenario_id"] in ids]
        if args.mode == "nlu"
        else boundary
    )
    function = (
        (lambda t: nlu_case(t, documents, model.make_llm))
        if args.mode == "nlu"
        else (lambda t: boundary_case(t, documents, chunks, model.make_llm))
    )
    config = {
        "mode": args.mode,
        "dataset_sha256": file_hash(args.dataset / "all_test.jsonl"),
        "source_code_sha256": file_hash(__file__),
        "generation_model": "qwen",
        "expected_cases": len(cases),
        "index_generation": (args.index / "CURRENT").read_text().strip(),
        "nlu_context": "Original user questions only; supplied paper scope; no expected answers",
        "faults_are_controlled": True,
        "source_injection_uses_real_api": args.mode == "boundary",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_cases(cases, function, args.output, config)


if __name__ == "__main__":
    main()
