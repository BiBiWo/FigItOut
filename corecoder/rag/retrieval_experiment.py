"""Development-only paired retrieval ablation; never use evaluation labels for context generation."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

from .config import configuration, make_embedder
from .contextual import apply_context_reviews, retrieval_texts
from .documents import chunk_documents, load_documents
from .evaluation import evaluate, evidence_units, fingerprint, load_jsonl, write_json, write_jsonl, write_summary
from .index import KnowledgeBase
from .reranking import CrossEncoderReranker


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contexts", type=Path, default=Path(".evidencedesk/contexts.json"))
    parser.add_argument("--skip-contextual", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("reports/retrieval_ablation.json"))
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus/qasper_engineering.json"))
    parser.add_argument("--tasks", type=Path, default=Path("data/eval/dev.jsonl"))
    parser.add_argument("--baseline-index", type=Path)
    parser.add_argument("--structure-index", type=Path, default=Path(".evidencedesk/index-structure"))
    parser.add_argument("--contextual-index", type=Path, default=Path(".evidencedesk/index-contextual"))
    parser.add_argument("--candidate-pool", type=int, choices=(20, 40), default=20)
    parser.add_argument("--retrieval-mode", choices=("hybrid", "bm25", "dense"), default="hybrid")
    parser.add_argument("--skip-rerank", action="store_true")
    parser.add_argument("--context-reviews", type=Path, default=Path("eval/context_review_overrides.json"))
    parser.add_argument("--reviewed-contexts", type=Path, default=Path(".evidencedesk/contexts-reviewed.json"))
    args = parser.parse_args(argv)
    start = time.monotonic()
    tasks = load_jsonl(args.tasks)
    if not tasks or any(t["split"] != "dev" for t in tasks):
        raise ValueError("This experiment accepts non-empty development tasks only")
    original = Path(".evidencedesk/index-original")
    baseline_path = args.baseline_index or (original if (original / "CURRENT").exists() else Path(".evidencedesk/index"))
    destinations = [args.structure_index] + ([] if args.skip_contextual else [args.contextual_index])
    resolved = [p.resolve() for p in [baseline_path, *destinations]]
    if len(set(resolved)) != len(resolved):
        raise ValueError("Baseline and generated index paths must be distinct")
    if not args.skip_contextual and args.contexts.resolve() == args.reviewed_contexts.resolve():
        raise ValueError("Reviewed contexts must not overwrite raw model contexts")
    docs = load_documents(args.corpus)
    chunks = [asdict(c) for c in chunk_documents(docs, 350)]
    mapping = {c["chunk_id"]: c for c in chunks}
    values = configuration()
    embedder = make_embedder(values)
    reranker = None if args.skip_rerank else CrossEncoderReranker()
    baseline = KnowledgeBase(baseline_path, embedder)
    if len(baseline._chunks) != len(chunks) or any(baseline.read(c["chunk_id"]) != c for c in chunks):
        raise ValueError("Baseline corpus differs")
    variants = [("original", baseline)]
    structure = KnowledgeBase(args.structure_index, embedder)
    build = {"structure": structure.build(chunks, retrieval_texts(chunks), {"kind": "structure"})}
    variants.append(("structure", structure))
    if not args.skip_contextual:
        contexts = json.loads(args.contexts.read_text())
        review_path = args.context_reviews
        overrides = json.loads(review_path.read_text()) if review_path.exists() else {}
        contexts = apply_context_reviews(contexts, overrides)
        write_json(args.reviewed_contexts, contexts)
        enhanced = KnowledgeBase(args.contextual_index, embedder)
        profile = {
            "kind": "contextual",
            "contexts_sha256": fingerprint(contexts),
            "prompt_version": "contextual-v1",
            "context_review_sha256": fingerprint(overrides),
        }
        build["contextual"] = enhanced.build(chunks, retrieval_texts(chunks, contexts), profile)
        variants.append(("contextual", enhanced))
    predictions, details = [], []
    for task in tasks:
        if not task.get("score_eligible", True):
            continue
        gold = {(e["doc_id"], e["paragraph_id"]) for e in task["gold_evidence"]} if not task["unanswerable"] else set()
        for name, kb in variants:
            begin = time.monotonic()
            candidates = kb.search(
                task["question"],
                top_k=args.candidate_pool,
                doc_id=task["doc_ids"][0] if len(task["doc_ids"]) == 1 else None,
                mode=args.retrieval_mode,
                rerank=False,
                candidate_k=args.candidate_pool,
            )
            retrieval_seconds = time.monotonic() - begin
            ids = [c["chunk_id"] for c in candidates]
            arms = [(name, ids, retrieval_seconds)]
            scores = []
            if reranker is not None:
                begin = time.monotonic()
                scores = reranker.score(task["question"], [kb._retrieval_texts[cid] for cid in ids])
                rerank_seconds = time.monotonic() - begin
                reranked = [cid for cid, _ in sorted(zip(ids, scores), key=lambda item: (-item[1], item[0]))]
                arms.append((name + "+rerank", reranked, retrieval_seconds + rerank_seconds))
            for arm, ranking, elapsed in arms:
                predictions.append(
                    {
                        "task_id": task["task_id"],
                        "arm": arm,
                        "first_search_ids": ranking[:5],
                        "all_search_ids": ids,
                        "result": {"status": "not_generated", "answer": ""},
                    }
                )
                details.append(
                    {
                        "task_id": task["task_id"],
                        "arm": arm,
                        "candidate_ids": ids,
                        "candidate_recall": len(gold & evidence_units(ids, mapping)) / len(gold) if gold else None,
                        "reranker_scores": dict(zip(ids, scores)) if arm.endswith("+rerank") else None,
                        "elapsed_seconds": elapsed,
                        "reranker_usage": dict(reranker.last_usage) if arm.endswith("+rerank") else None,
                    }
                )
        # Save progress after every question; an interrupted experiment is never reported as complete.
        write_jsonl(args.output.with_suffix(".predictions.jsonl"), predictions)
        print(json.dumps({"finished_task": task["task_id"], "predictions": len(predictions)}), flush=True)
    report, packets = evaluate(tasks, predictions, mapping)
    report.update(
        scope="development_retrieval_ablation_raw_final_questions",
        holdout_predictions=False,
        candidate_pool=args.candidate_pool,
        rrf_candidates_per_channel=args.candidate_pool,
        corpus_path=str(args.corpus),
        tasks_path=str(args.tasks),
        embedding_fingerprint=embedder.fingerprint,
        reranker_fingerprint=reranker.fingerprint if reranker is not None else None,
        retrieval_mode=args.retrieval_mode,
        generation_api_calls=0,
        builds=build,
        details=details,
        index_manifests={name: kb.manifest for name, kb in variants},
        elapsed_seconds=time.monotonic() - start,
        caveat="Original paragraph fragment hits; not semantic answer correctness. Multi-turn uses raw final question. Timing is single-run and not randomized.",
    )
    for name, summary in report["arms"].items():
        ds = [d for d in details if d["arm"] == name]
        summary["mean_seconds"] = sum(d["elapsed_seconds"] for d in ds) / len(ds)
        rr = [d["candidate_recall"] for d in ds if d["candidate_recall"] is not None]
        summary[f"candidate_recall_at_{args.candidate_pool}"] = sum(rr) / len(rr) if rr else None
    report["paired_changes_vs_original"] = {}
    baseline_scores = {r["task_id"]: r["metrics"]["recall_at_5"] for r in report["rows"] if r["arm"] == "original"}
    for arm in report["arms"]:
        pairs = [
            (r["task_id"], baseline_scores[r["task_id"]], r["metrics"]["recall_at_5"])
            for r in report["rows"]
            if r["arm"] == arm and r["metrics"]["recall_at_5"] is not None
        ]
        report["paired_changes_vs_original"][arm] = {
            "n": len(pairs),
            "improved": [tid for tid, a, b in pairs if b > a],
            "regressed": [tid for tid, a, b in pairs if b < a],
            "unchanged": sum(a == b for _, a, b in pairs),
            "macro_recall_delta": sum(b - a for _, a, b in pairs) / len(pairs),
        }
    write_json(args.output, report)
    write_summary(args.output.with_suffix(".md"), report)
    with args.output.with_suffix(".md").open("a") as handle:
        handle.write(f"\n| arm | 候选Recall@{args.candidate_pool} | 平均检索秒数 | 召回改善/退步/持平题数 |\n|---|---|---|---|\n")
        for arm, summary in report["arms"].items():
            paired = report["paired_changes_vs_original"][arm]
            handle.write(
                f"| {arm} | {summary[f'candidate_recall_at_{args.candidate_pool}']:.2%} | {summary['mean_seconds']:.3f} | "
                f"{len(paired['improved'])}/{len(paired['regressed'])}/{paired['unchanged']} |\n"
            )
    write_jsonl(args.output.with_suffix(".packets.jsonl"), packets)
    print(json.dumps({"report": str(args.output), "elapsed_seconds": report["elapsed_seconds"]}))


if __name__ == "__main__":
    main()
