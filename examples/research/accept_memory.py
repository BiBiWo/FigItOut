"""Real SJTU-only development acceptance of explicit cross-session memory.

This is a small paired demonstration, not an independent benchmark. Never sends
evaluation answers to a model and never uses the user's application memory DB.
"""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

from corecoder.rag.config import ResearchConfig, configuration, make_embedder
from corecoder.rag.evaluation import write_json
from corecoder.rag.index import KnowledgeBase
from corecoder.rag.memory import MemoryStore, current_source_versions
from corecoder.rag.research import ResearchRunner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shell-config", type=Path)
    parser.add_argument("--index", type=Path, default=Path(".evidencedesk/segmentation-index-base"))
    parser.add_argument("--memory-db", type=Path, default=Path(".evidencedesk/memory-acceptance.sqlite"))
    parser.add_argument("--output", type=Path, default=Path("reports/memory_live_acceptance.json"))
    args = parser.parse_args()
    if args.memory_db.exists():
        raise ValueError("Use a new acceptance DB; existing application memory must not be modified")
    values = configuration(args.shell_config)
    # No OpenAI fallback in an acceptance script authorized only for SJTU.
    config = ResearchConfig("qwen", values["SJTU_API_KEY"], values["SJTU_BASE_URL"], max_output_tokens=2000)
    kb = KnowledgeBase(args.index, make_embedder(values))
    store = MemoryStore(args.memory_db)
    owner = "memory-development-acceptance"
    store.put(
        owner,
        "preference/classification",
        "我偏好中文研究总结。方法分类时按空间特征、时间建模、记忆机制、效率四个维度组织，允许一篇多标签。"
        "结尾注明：适用范围：当前五篇论文。不要跨数据集直接比较性能高低。当前用户的明确要求优先。",
    )
    versions = current_source_versions(kb)
    store.put(
        owner,
        "research/boundary-focus",
        "用户的研究关注点是超声视频分割的边界细节，希望阅读 MWNet 时留意相关设计。此条是阅读偏好，不是论文结论。",
        {key: value for key, value in versions.items() if key in {"seg:mwnet", "pdf:seg:mwnet"}},
    )
    classification = "Classify the segmentation methods in this library, allow multiple labels per paper, and cite your sources."
    cases = [
        ("classification_memory_on", True, None, classification),
        ("classification_memory_off", False, None, classification),
        (
            "research_note_new_session",
            True,
            "seg:mwnet",
            "请检索我以前保存的研究笔记中关于『边界细节』的内容，并依据论文说明 MWNet 的处理思路。",
        ),
    ]
    report = {
        "model": "qwen",
        "provider": "SJTU",
        "development_only": True,
        "independent_benchmark": False,
        "fresh_session_each_run": True,
        "memory_db": str(args.memory_db),
        "records": [],
        "human_reviewed": False,
        "index_manifest": kb.manifest,
        "source_sha256": {
            name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
            for name in [
                "corecoder/rag/research.py",
                "corecoder/rag/nlu.py",
                "corecoder/rag/delegation.py",
                "corecoder/rag/memory.py",
            ]
        },
    }
    for name, enabled, doc_id, question in cases:
        if report["records"]:
            time.sleep(6)
        print(f"Starting {name}", flush=True)
        runner = ResearchRunner(
            kb,
            config.make_llm(),
            doc_id=doc_id,
            query_rewrite=True,
            citation_repair=True,
            memory_store=store,
            memory_enabled=enabled,
            memory_owner=owner,
            max_calls=16,
            max_tool_calls=32,
            max_rounds=10,
            max_seconds=180,
            max_total_tokens=80000,
            max_output_tokens=2000,
        )
        start = time.monotonic()
        result = runner.run(question)
        session_path = args.output.with_name(args.output.stem + "_" + name + ".session.json")
        runner.save(session_path)
        report["records"].append(
            {
                "case": name,
                "question": question,
                "result": result,
                "session_path": str(session_path),
                "elapsed_seconds": time.monotonic() - start,
            }
        )
        report["provider_attempts"] = sum(r["result"]["usage"]["provider_attempts"] for r in report["records"])
        write_json(args.output, report)
        print(f"Finished {name}: {result['status']}", flush=True)


if __name__ == "__main__":
    main()
