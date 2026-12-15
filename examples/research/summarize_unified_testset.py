"""Derive all-test metrics from saved requests; never treat missing reviews as passes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from corecoder.rag.evaluation import fingerprint, load_jsonl, review_packet, score_packet, write_json
from corecoder.rag.index import KnowledgeBase
from corecoder.rag.visual import VisualStore
from examples.research.evaluate_visual_tasks import packet_for, score_packets
from examples.research.review_evaluation import empty_answer_review
from examples.research.review_unified_testset import empty_visual_review


def saved_rows(directory, tasks):
    result = {}
    for t in tasks:
        identifier = t.get("task_id", t.get("scenario_id"))
        p = directory / (fingerprint(identifier)[:24] + ".json")
        if p.exists():
            row = json.loads(p.read_text())
            if row.get("complete"):
                result[identifier] = row
    return result


def mean(values):
    values = [v for v in values if v is not None]
    return {"mean": sum(values) / len(values) if values else None, "n": len(values)}


def success_bounds(values):
    values = list(values)
    if any(v not in (0, 1, None) for v in values):
        raise ValueError("Task success must be binary or unreviewed")
    total = len(values)
    passed = sum(v == 1 for v in values)
    unknown = sum(v is None for v in values)
    return {
        "observed_tasks": total,
        "known_passes": passed,
        "known_failures": total - unknown - passed,
        "unreviewed": unknown,
        "lower": passed / total if total else None,
        "upper": (passed + unknown) / total if total else None,
        "interpretation": "Bounds on completed tasks; unreviewed answers are neither passes nor failures.",
    }


def claim_error_metrics(review):
    claims = review["claims"]
    if not claims or any(type(c.get("contradicted")) is not bool for c in claims):
        return {"contradiction_rate": None, "insufficient_support_rate": None}
    if any(c["contradicted"] and c["verdict"] != "unsupported" for c in claims):
        raise ValueError("A contradicted claim must be unsupported")
    return {
        "contradiction_rate": sum(c["contradicted"] for c in claims) / len(claims),
        "insufficient_support_rate": sum(c["verdict"] != "supported" and not c["contradicted"] for c in claims) / len(claims),
    }


def provider_failure_metrics(predictions):
    counts = Counter()
    for record in predictions.values():
        turns = [t["result"] for t in record.get("turn_results", [])] or [record["result"]]
        errors = [e.get("error_type", "") for turn in turns for e in turn.get("trace", []) if e.get("event") == "model_error"]
        counts["rate_limit_affected_tasks"] += any("RateLimit" in error for error in errors)
        counts["timeout_affected_tasks"] += any("Timeout" in error for error in errors)
    total = len(predictions)
    return {
        "task_denominator": total,
        **{
            key: {"count": counts[key], "rate": counts[key] / total if total else None}
            for key in ("rate_limit_affected_tasks", "timeout_affected_tasks")
        },
        "scope": "Any recorded model_error in any turn; not a per-provider-attempt failure rate.",
    }


def source_task_audits(tasks, predictions, directory):
    """Keep direct task judgments separate from model claims and atomic rates."""
    rows = []
    for task in tasks:
        tid = task["task_id"]
        path = directory / (fingerprint(tid)[:24] + ".json")
        if not path.exists():
            continue
        decision = json.loads(path.read_text())
        record = predictions.get(tid)
        if record is None or decision.get("prediction_sha256") != fingerprint(record):
            raise ValueError("Source audit belongs to a different prediction")
        packet = record["packet"]
        if (
            decision.get("task_id") != tid
            or packet.get("task_id") != tid
            or packet["answer"] != record["result"]["answer"]
            or packet["status"] != record["result"]["status"]
            or decision.get("packet_sha256") != packet["packet_sha256"]
            or fingerprint({k: v for k, v in packet.items() if k != "packet_sha256"}) != packet["packet_sha256"]
            or fingerprint(packet["task"]) != fingerprint(task)
        ):
            raise ValueError("Source audit task/packet changed")
        grade, facts, points = decision.get("strict_success"), decision.get("all_facts_supported"), decision.get("points")
        passing_packet = (
            packet["status"] == ("insufficient_evidence" if task["unanswerable"] else "ok")
            and bool(packet["answer"].strip())
            and not packet.get("invalid_citation_ids")
            and not packet.get("malformed_citation")
            and (
                bool(packet.get("valid_visual_citation_ids")) and packet.get("visual_citation_source_recall") == 1
                if task["requires_visual"]
                else task["unanswerable"] or bool(packet.get("valid_citation_ids"))
            )
        )
        if (
            type(grade) is not int
            or grade not in (0, 1)
            or facts is not None
            and type(facts) is not bool
            or not isinstance(points, list)
            or len(points) != len(task["expected_points"])
            or any(type(p) is not bool for p in points)
            or type(decision.get("constraints_met")) is not bool
            or decision.get("human_reviewed") is not False
            or not isinstance(decision.get("reason"), str)
            or not decision["reason"].strip()
            or grade == 1
            and not (all(points) and decision["constraints_met"] and facts is True and passing_packet)
        ):
            raise ValueError("Invalid source task decision")
        checks = decision.get("source_checks")
        if not isinstance(checks, list) or grade == 1 and packet["answer"].strip() and not checks:
            raise ValueError("Source checks required")
        chunks = {c["chunk_id"]: c for c in packet.get("read_chunks", packet.get("read_text_chunks", []))}
        images = {c["visual_id"]: c for c in packet.get("source_images", [])}
        for check in checks:
            if "chunk_id" in check:
                if (
                    check["chunk_id"] not in chunks
                    or not check.get("quote")
                    or check["quote"] not in chunks[check["chunk_id"]]["text"]
                ):
                    raise ValueError("Source audit uses an unread or nonliteral text quote")
            elif "visual_id" in check:
                image = images.get(check["visual_id"])
                if (
                    image is None
                    or check.get("image_sha256") != image["image_sha256"]
                    or hashlib.sha256(Path(image["image"]).read_bytes()).hexdigest() != image["image_sha256"]
                    or not image.get("source")
                    or not image.get("pdf_sha256")
                    or hashlib.sha256(Path(image["source"]).read_bytes()).hexdigest() != image["pdf_sha256"]
                ):
                    raise ValueError("Source audit uses an unread or changed image")
            else:
                raise ValueError("Unknown source check")
        if (
            grade == 1
            and task["requires_visual"]
            and not set(packet["valid_visual_citation_ids"]) <= {check["visual_id"] for check in checks if "visual_id" in check}
        ):
            raise ValueError("Passing visual audit must inspect every cited original image")
        gold = {(e["doc_id"], e["paragraph_id"]): e["text"] for e in task["gold_evidence"]} if not task["unanswerable"] else {}
        covered = set()
        for support in decision.get("gold_evidence_support", []):
            key = (support["doc_id"], support["paragraph_id"])
            chunk = chunks.get(support["chunk_id"])
            if (
                key not in gold
                or chunk is None
                or chunk["doc_id"] != key[0]
                or key[1] not in chunk["paragraph_ids"]
                or support["chunk_id"] not in packet.get("valid_citation_ids", [])
                or not support.get("answer_quote")
                or support["answer_quote"] not in packet["answer"]
                or not support.get("evidence_quote")
                or support["evidence_quote"] not in gold[key]
                or support["evidence_quote"] not in chunk["text"]
                or not support.get("reason")
            ):
                raise ValueError("Gold use must bind actual answer, cited/read chunk and original gold paragraph")
            covered.add(key)
        rows.append(
            {
                "task_id": tid,
                "kind": task["core_kind"],
                "strict_success": grade,
                "all_facts_supported": facts,
                "required_points_coverage": sum(points) / len(points) if points else None,
                "nonempty": bool(packet["answer"].strip()),
                "decision_sha256": fingerprint(decision),
                "reference_scope_caveat": decision.get("reference_scope_caveat"),
                "reason": decision["reason"],
                "gold_information_use_recall": len(covered) / len(gold) if gold and "gold_evidence_support" in decision else None,
            }
        )
    by_id = {r["task_id"]: r for r in rows}
    return {
        "expected": len(tasks),
        "audited": len(rows),
        "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "human_reviewed": False,
        "task_success": mean(r["strict_success"] for r in rows),
        "required_points_coverage": mean(r["required_points_coverage"] for r in rows),
        "required_points_all_satisfied": mean(
            None if r["required_points_coverage"] is None else r["required_points_coverage"] == 1 for r in rows
        ),
        "completed_task_bounds": success_bounds(by_id[tid]["strict_success"] if tid in by_id else None for tid in predictions),
        "answer_level_source_support": mean(r["all_facts_supported"] for r in rows if r["nonempty"]),
        "text_gold_information_use_recall": mean(r["gold_information_use_recall"] for r in rows),
        "source_support_unknown": [r["task_id"] for r in rows if r["nonempty"] and r["all_facts_supported"] is None],
        "missing": [t["task_id"] for t in tasks if t["task_id"] not in by_id],
        "by_kind": {
            kind: {
                "audited": sum(r["kind"] == kind for r in rows),
                "task_success": mean(r["strict_success"] for r in rows if r["kind"] == kind),
            }
            for kind in sorted({t["core_kind"] for t in tasks})
        },
        "atomic_claim_metrics": None,
        "rows": rows,
        "caveat": "Direct assistant task/source judgments, not independent human gold. Answer-level support is not atomic faithfulness; mechanical quote/image checks do not prove semantic entailment.",
    }


def summarize(dataset, run, reviews, boundary_dir, output, source_audits=None):
    tasks, boundary = load_jsonl(dataset / "test.jsonl"), load_jsonl(dataset / "boundary.jsonl")
    views = json.loads((dataset / "component_views.json").read_text())["views"]
    config = json.loads((run / "config.json").read_text())
    index = Path(config["index"])
    if (index / "CURRENT").read_text().strip() != config["index_generation"]:
        raise ValueError("Index changed since generation")
    kb = KnowledgeBase(index, SimpleNamespace(fingerprint=config["index_manifest"]["embedding_fingerprint"]))
    store = VisualStore(index / "visuals")
    predictions = saved_rows(run, tasks)
    boundary_results = saved_rows(boundary_dir, boundary)
    audit_path = boundary_dir / "assistant_review.json"
    audits = json.loads(audit_path.read_text())["rows"] if audit_path.exists() else []
    for audit in audits:
        tid = audit["scenario_id"]
        row = boundary_results.get(tid)
        if row is None or fingerprint(row) != audit["prediction_sha256"]:
            raise ValueError("Boundary review belongs to a different prediction")
        if row.get("passed") is not None or (audit.get("passed") is not None and type(audit["passed"]) is not bool):
            raise ValueError("Boundary semantic audit may only resolve pending judgments")
        boundary_results[tid] = {**row, "passed": audit["passed"], "assistant_review": audit}
    text_rows, image_packets, image_reviews, nlu_rows = [], [], [], []
    unknown_reviews, quality_rows = [], []
    review_sources, review_methods = Counter(), Counter()
    indexed_directory = reviews.parent / "reviews-indexed"
    indexed_config = indexed_directory / "config.json"
    if indexed_config.exists() and json.loads(indexed_config.read_text())["generation_config_sha256"] != fingerprint(config):
        raise ValueError("Indexed recovery belongs to another generation configuration")
    for task in tasks:
        tid = task["task_id"]
        if tid not in predictions:
            continue
        record = predictions[tid]
        path = reviews / (fingerprint(tid)[:24] + ".json")
        attempt = json.loads(path.read_text()) if path.exists() else {}
        original_attempt = attempt
        fallback_path = reviews / "assistant" / path.name
        if attempt.get("status") in {"failed", "interrupted"} and fallback_path.exists():
            fallback = json.loads(fallback_path.read_text())
            if fallback.get("parent_review_attempt_sha256") != fingerprint(attempt):
                raise ValueError("Assistant audit does not match retained failed review")
            if fallback.get("status") == "ok":
                attempt = fallback
        recovered_path = indexed_directory / path.name
        if attempt.get("status") in {"failed", "interrupted"} and recovered_path.exists():
            recovered = json.loads(recovered_path.read_text())
            if (
                not indexed_config.exists()
                or recovered.get("parent_review_attempt_sha256") != fingerprint(original_attempt)
                or recovered.get("prediction_sha256") != fingerprint(record)
            ):
                raise ValueError("Indexed recovery does not match the original prediction/review")
            if recovered.get("status") == "ok":
                attempt = recovered
        if attempt.get("status") == "ok" and attempt.get("prediction_sha256") != fingerprint(record):
            raise ValueError("Review belongs to a different prediction")
        review = attempt.get("review") if attempt.get("status") == "ok" else None
        packet = record.get("packet")
        packet = packet or (
            packet_for(task, record["result"], SimpleNamespace(evidence={}), store, kb)
            if task["requires_visual"]
            else review_packet(task, record, kb._by_id)
        )
        if review is None and not packet["answer"].strip():
            review = empty_visual_review(packet) if task["requires_visual"] else empty_answer_review(packet)
        if review is None:
            unknown_reviews.append(tid)
        if task["requires_visual"]:
            image_packets.append(packet)
            if review is not None:
                image_reviews.append(review)
        else:
            packet = packet or review_packet(task, record, kb._by_id)
            metrics = score_packet(packet, kb._by_id, review)["metrics"]
            metrics["complete_evidence_at_5"] = int(metrics["recall_at_5"] == 1) if metrics["recall_at_5"] is not None else None
            text_rows.append(
                {
                    "task_id": tid,
                    "kind": task["core_kind"],
                    "language": task["language"],
                    "status": record["result"]["status"],
                    "metrics": metrics,
                }
            )
        if review is not None:
            review_sources[review["reviewer"]] += 1
            review_methods[
                review.get("review_method", "empty_answer_rule" if review["reviewer_type"] == "rule" else "literal_quote_review")
            ] += 1
            citations_key = "valid_visual_citation_ids" if task["requires_visual"] else "valid_citation_ids"
            supported_key = "supported_visual_citations" if task["requires_visual"] else "supported_citations"
            id_key = "visual_id" if task["requires_visual"] else "chunk_id"
            cited = set(packet[citations_key])
            supported = {c[id_key] for c in review.get(supported_key, [])}
            quality_rows.append(
                {
                    "task_id": tid,
                    "required_points_coverage": sum(review["points"]) / len(review["points"]) if review["points"] else None,
                    "citation_id_support_precision": len(cited & supported) / len(cited) if cited else None,
                    "citation_support_precision": None,
                    **claim_error_metrics(review),
                }
            )
        if tid in views["nlu"]:
            plan = record["turn_results"][-1]["result"].get("query_plan") if record["turn_results"] else None
            nlu_rows.append(
                {
                    "scenario_id": tid,
                    "plan": plan,
                    "expected_doc_ids": task["doc_ids"],
                    "expected_clarification": False,
                    "scope_exact": set(plan["doc_ids"]) == set(task["doc_ids"]) if plan else False,
                    "clarification_correct": plan.get("needs_clarification") is False if plan else False,
                    "predicted_clarification": plan.get("needs_clarification") if plan else None,
                    "schema_valid": plan is not None,
                    "semantic_review": "pending",
                }
            )
    for task in boundary:
        tid = task["scenario_id"]
        if tid in views["nlu"] and tid in boundary_results:
            row = boundary_results[tid]
            plan = row.get("plan")
            nlu_rows.append(
                {
                    "scenario_id": tid,
                    "plan": plan,
                    "expected_doc_ids": task["expected_doc_ids"],
                    "expected_clarification": task["needs_clarification"],
                    "scope_exact": row.get("scope_exact", False),
                    "clarification_correct": row.get("clarification_correct", False),
                    "predicted_clarification": plan.get("needs_clarification") if plan else None,
                    "schema_valid": row.get("schema_valid", False),
                    "semantic_review": "pending",
                }
            )
    nlu_audit_path = run / "nlu-assistant-review.json"
    nlu_audits = json.loads(nlu_audit_path.read_text())["rows"] if nlu_audit_path.exists() else []
    nlu_by_id = {r["scenario_id"]: r for r in nlu_rows}
    task_by_id = {t.get("task_id", t.get("scenario_id")): t for t in tasks + boundary}
    for audit in nlu_audits:
        tid = audit["scenario_id"]
        original = predictions.get(tid) or boundary_results.get(tid)
        if (
            tid not in nlu_by_id
            or original is None
            or fingerprint(original) != audit["prediction_sha256"]
            or fingerprint(task_by_id[tid]) != audit["task_sha256"]
        ):
            raise ValueError("NLU review belongs to a different task/prediction")
        if type(audit.get("joint_pass")) is not bool:
            raise ValueError("NLU audit needs a boolean joint decision")
        nlu_by_id[tid].update(semantic_review="assistant_reviewed", semantic_audit=audit)
    visual_report = score_packets(image_packets, image_reviews)
    all_metrics = [r["metrics"] for r in text_rows] + [r["metrics"] for r in visual_report["rows"]]
    refusal = [r for r in text_rows if r["kind"] == "insufficient_evidence_text"]
    relevant = [r for r in text_rows if r["task_id"] in views["text_retrieval"]]
    tp = sum(r["expected_clarification"] and r["predicted_clarification"] is True for r in nlu_rows)
    fp = sum(not r["expected_clarification"] and r["predicted_clarification"] is True for r in nlu_rows)
    fn = sum(r["expected_clarification"] and r["predicted_clarification"] is not True for r in nlu_rows)
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    status_counts = Counter(p["result"]["status"] for p in predictions.values())
    latencies = sorted(p.get("elapsed_seconds", 0) for p in predictions.values())
    attempts = [json.loads(p.read_text()) for p in reviews.glob("*.json") if len(p.stem) == 24]
    indexed_attempts = [json.loads(p.read_text()) for p in indexed_directory.glob("*.json") if len(p.stem) == 24]
    attempts += indexed_attempts
    report = {
        "status": "complete_predictions_pending_quality_audit" if len(predictions) == 200 else "partial_not_final",
        "expected_core": 200,
        "completed_core": len(predictions),
        "expected_boundary": 40,
        "completed_boundary": len(boundary_results),
        "unique_scenarios": 240,
        "split": "test",
        "independent_blind_test": False,
        "human_reviewed": False,
        "text_retrieval": {
            k: mean(r["metrics"][k] for r in relevant)
            for k in ("hit_at_5", "recall_at_5", "complete_evidence_at_5", "cumulative_evidence_recall")
        },
        "text_retrieval_expected": 120,
        "text_retrieval_observed": len(relevant),
        "visual": visual_report,
        "answer": {
            k: mean(r.get(k) for r in all_metrics)
            for k in ("task_success", "faithfulness", "unsupported_claim_rate", "uncertain_claim_rate")
        },
        "completed_task_success_bounds": success_bounds(r.get("task_success") for r in all_metrics),
        "answer_review_coverage": {
            "reviewed": len(predictions) - len(unknown_reviews),
            "expected": 200,
            "missing_or_failed": unknown_reviews,
            "reviewer_counts": dict(review_sources),
            "review_method_counts": dict(review_methods),
            "nonempty_answers": sum(bool(r["result"].get("answer", "").strip()) for r in predictions.values()),
            "nonempty_answer_reviews": sum(
                bool(r["result"].get("answer", "").strip()) and tid not in unknown_reviews for tid, r in predictions.items()
            ),
        },
        "reviewed_answer_quality": {
            key: mean(r[key] for r in quality_rows)
            for key in (
                "required_points_coverage",
                "citation_support_precision",
                "citation_id_support_precision",
                "contradiction_rate",
                "insufficient_support_rate",
            )
        },
        "text_citation_evidence_recall": mean(
            r["metrics"]["citation_evidence_recall"] for r in text_rows if r["kind"] != "insufficient_evidence_text"
        ),
        "insufficient_evidence_refusal": mean(r["metrics"]["refusal_accuracy"] for r in refusal),
        "nlu": {
            "expected": 80,
            "observed": len(nlu_rows),
            "scope_exact": mean(r["scope_exact"] for r in nlu_rows),
            "schema_validity": mean(r["schema_valid"] for r in nlu_rows),
            "clarification_decision_accuracy": mean(r["clarification_correct"] for r in nlu_rows),
            "clarification_precision": precision,
            "clarification_recall": recall,
            "clarification_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0,
            "semantic_intent_constraint_pass": mean(r["semantic_audit"]["joint_pass"] for r in nlu_rows if "semantic_audit" in r),
            "intent_accuracy_reviewed": mean(
                r["semantic_audit"].get("intent_correct") for r in nlu_rows if "semantic_audit" in r
            ),
            "reference_resolution_accuracy_reviewed": mean(
                r["semantic_audit"].get("reference_resolution_correct") for r in nlu_rows if "semantic_audit" in r
            ),
            "reference_action_accuracy_scope": "The aggregate above includes unresolved-reference clarification and multi-turn resolution; the dedicated multi-turn metric below excludes boundary tasks.",
            "multiturn_reference_resolution_accuracy": mean(
                r["semantic_audit"].get("reference_resolution_correct")
                for r in nlu_rows
                if "semantic_audit" in r and task_by_id[r["scenario_id"]].get("core_kind") == "multiturn_text"
            ),
            "unresolved_reference_clarification_accuracy": mean(
                r["clarification_correct"] for r in nlu_rows if task_by_id[r["scenario_id"]].get("kind") == "unresolved_reference"
            ),
            "semantic_reviewed": len(nlu_audits),
            "semantic_review_status": "assistant_review_complete" if len(nlu_audits) == 80 else "partial_pending",
            "rows": nlu_rows,
        },
        "boundary": {
            "expected_component": 60,
            "extra_observed": len(boundary_results),
            "extra_pass": mean(r.get("passed") for r in boundary_results.values()),
            "extra_pass_count": sum(r.get("passed") is True for r in boundary_results.values()),
            "extra_fail_count": sum(r.get("passed") is False for r in boundary_results.values()),
            "extra_unevaluated": [k for k, r in boundary_results.items() if r.get("passed") is None],
            "refusal_observed": len(refusal),
            "refusal_pass": mean(r["metrics"]["refusal_accuracy"] for r in refusal),
        },
        "operations": {
            "statuses": dict(status_counts),
            "answer_coverage": sum(bool(r["result"].get("answer", "").strip()) for r in predictions.values()) / len(predictions)
            if predictions
            else None,
            "provider_attempts": sum(r["result"]["usage"].get("provider_attempts", 0) for r in predictions.values()),
            "reported_tokens": sum(
                r["result"]["usage"].get(k, 0) for r in predictions.values() for k in ("prompt_tokens", "completion_tokens")
            ),
            "unreported_calls": sum(r["result"]["usage"].get("unreported_calls", 0) for r in predictions.values()),
            "inflight_usage_unknown": sum(bool(r.get("inflight_usage_unknown")) for r in predictions.values()),
            "p50_seconds": latencies[(len(latencies) - 1) // 2] if latencies else None,
            "latency_quantile_method": "nearest_rank",
            "provider_failures": provider_failure_metrics(predictions),
            "p95_seconds": latencies[math.ceil(len(latencies) * 0.95) - 1] if latencies else None,
        },
        "judge_operations": {
            "attempts": sum(a.get("provider_attempts", 0) for a in attempts),
            "reported_tokens": sum((a.get("usage") or {}).get("total_tokens", 0) for a in attempts),
            "failed": sum(a.get("status") in {"failed", "interrupted"} for a in attempts),
            "in_flight": sum(a.get("status") == "started" for a in attempts),
            "indexed_recovery": {
                "validated": sum(a.get("status") == "ok" for a in indexed_attempts),
                "failed": sum(a.get("status") in {"failed", "interrupted"} for a in indexed_attempts),
                "provider_attempts": sum(a.get("provider_attempts", 0) for a in indexed_attempts),
            },
            "usage_unknown": sum(a.get("usage_unknown", False) for a in attempts),
        },
        "text_rows": text_rows,
        "caveats": [
            "Partial denominators must not be presented as final suite scores.",
            "Model judge results are not independent human accuracy.",
            "Citation ID support precision deduplicates IDs; claim/citation association precision is not measured by that proxy.",
            "Visual recall credits a page covering the source region, not fine localization.",
            "Source ambiguity and human-review candidates are in data/segmentation_test_v2/quality_review.json.",
        ],
    }
    if len(predictions) == 200 and not unknown_reviews and report["judge_operations"]["in_flight"] == 0:
        report["status"] = "complete_predictions_and_reviews"
    if source_audits is not None:
        report["source_task_audit"] = source_task_audits(tasks, predictions, source_audits)
        if len(predictions) == 200 and report["source_task_audit"]["audited"] == 200:
            report["status"] = "complete_predictions_and_source_task_audits"
    write_json(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/segmentation_test_v2"))
    parser.add_argument("--run", type=Path, default=Path(".evidencedesk/unified-test-v2/single-agent"))
    parser.add_argument("--reviews", type=Path, default=Path(".evidencedesk/unified-test-v2/reviews"))
    parser.add_argument("--boundary", type=Path, default=Path(".evidencedesk/unified-test-v2/boundary"))
    parser.add_argument("--output", type=Path, default=Path(".evidencedesk/unified-test-v2/summary.json"))
    parser.add_argument("--source-audits", type=Path, help="Direct task/source decisions; kept separate from model claim metrics")
    args = parser.parse_args()
    report = summarize(args.dataset, args.run, args.reviews, args.boundary, args.output, args.source_audits)
    progress = {k: report[k] for k in ("status", "completed_core", "completed_boundary", "answer_review_coverage")}
    if args.source_audits is not None:
        progress["source_task_audit"] = {
            k: report["source_task_audit"][k] for k in ("audited", "expected", "task_success", "atomic_claim_metrics")
        }
    print(json.dumps(progress, ensure_ascii=False))


if __name__ == "__main__":
    main()
