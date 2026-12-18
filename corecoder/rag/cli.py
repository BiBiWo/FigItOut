"""CLI for EvidenceDesk; the original corecoder command remains unchanged."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from .config import ResearchConfig, configuration, make_embedder, make_reranker


def _emit(value, output=None):
    text = json.dumps(value, ensure_ascii=False, indent=2)
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
    print(text)


def parser():
    p = argparse.ArgumentParser(
        prog="figitout" if Path(sys.argv[0]).stem == "figitout" else "evidencedesk", description="可追溯论文研究 Agent"
    )
    sub = p.add_subparsers(dest="command", required=True)
    undo = sub.add_parser("undo", help="无需模型API，撤销本工作区最近的write/edit检查点")
    undo.add_argument("--workspace", type=Path, required=True)
    serve = sub.add_parser("serve", help="启动本地论文研究网页")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--index", type=Path, default=Path(".evidencedesk/index"))
    serve.add_argument("--shell-config", type=Path)
    serve.add_argument("--model", help="网页主模型；不改变视觉工具的独立模型配置")
    serve.add_argument("--hooks-config", type=Path)
    serve.add_argument("--mcp-config", type=Path)
    serve.add_argument("--allow-tool", action="append", default=[])
    serve.add_argument("--no-dispatch", action="store_true", help="关闭原派发器，保留清单和Hooks")
    prepare = sub.add_parser("prepare", help="准备 QASPER 工程验证语料，不代表正式领域语料")
    prepare.add_argument("--output-dir", type=Path, default=Path("data"))
    prepare.add_argument("--papers", type=int, default=25)
    prepare.add_argument("--questions", type=int, default=10)
    prepare.add_argument("--include-holdout", action="store_true", help="准备25篇、40项工程验证任务，不用于调参")
    prepare.add_argument("--review-overrides", type=Path, help="重放已记录的语义审阅与标注修正")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--index", type=Path, default=Path(".evidencedesk/index"))
    common.add_argument("--backend", choices=["local", "api", "offline"], default="local")
    common.add_argument("--embedding-model")
    common.add_argument("--shell-config", type=Path, help="仅读取指定文件中的 SJTU 字面量赋值，不执行 shell")
    common.add_argument("--output", type=Path)
    ingest = sub.add_parser("ingest", parents=[common], help="从指定全部资料构建新索引快照")
    ingest.add_argument("sources", nargs="+", type=Path)
    ingest.add_argument("--chunk-tokens", type=int, default=350)
    ingest.add_argument("--contexts", type=Path, help="生成说明JSON；读取与引用仍返回原文")
    ingest.add_argument("--structure-only", action="store_true", help="只给检索文本补上论文标题和章节")
    ingest.add_argument("--default-reranker", help="将默认精排模型写入索引配置；不在入库时加载模型")
    ingest.add_argument("--reranker-revision", help="默认精排模型的固定revision")
    figures = sub.add_parser("figures", help="从本地PDF原生文字建立图表/页面目录，不读取评测标注")
    figures.add_argument("--corpus", type=Path, required=True)
    figures.add_argument("--index", type=Path, default=Path(".evidencedesk/index"))
    figures.add_argument("--regions", type=Path, help="可选file/page/bbox区域清单；忽略问题、答案和模型输出")
    figures.add_argument("--output", type=Path)
    search = sub.add_parser("search", parents=[common])
    search.add_argument("question")
    search.add_argument("--doc-id")
    search.add_argument("--top-k", type=int, default=5)
    search.add_argument("--mode", choices=["hybrid", "bm25", "dense"], default="hybrid")
    sub.add_parser("info", parents=[common])
    for name in ["ask", "compare", "team"]:
        ask = sub.add_parser(name, parents=[common])
        ask.add_argument("question")
        ask.add_argument("--doc-id")
        ask.add_argument("--model")
        ask.add_argument("--top-k", type=int, default=5)
        ask.add_argument("--max-rounds", type=int, default=8)
        ask.add_argument("--max-calls", type=int, default=20 if name == "team" else 12)
        ask.add_argument("--max-tool-calls", type=int, help="工具调用上限；默认沿用运行器设置（单Agent24，Team为max-calls×3）")
        ask.add_argument("--max-seconds", type=float, default=180 if name == "team" else 120)
        ask.add_argument("--max-total-tokens", type=int, default=80000 if name == "team" else 40000)
        ask.add_argument("--max-output-tokens", type=int, default=1024)
        ask.add_argument("--request-timeout", type=float, default=30)
        if name != "team":
            ask.add_argument("--rewrite-query", action="store_true", help="结构化消解指代并生成检索查询，计入本次预算")
        if name == "team":
            ask.add_argument("--doc-ids", nargs=2, required=True)
        if name == "ask":
            ask.add_argument("--mode", choices=["agent", "fixed"], default="agent")
            ask.add_argument("--session", type=Path, help="显式保存或恢复此会话文件")
            ask.add_argument("--memory-db", type=Path, default=Path(".evidencedesk/memory.sqlite"))
            ask.add_argument("--owner", default="local")
            ask.add_argument("--no-memory", action="store_true", help="禁用长期记忆加载与召回；正式对照应使用新会话")
            ask.add_argument("--recall", action="append", default=[], help="显式读取已保存记忆名称，可多次指定")
            ask.add_argument("--basic-tools", action="store_true", help="仅使用原搜索与阅读工具，关闭模型工具及自动记忆")
            ask.add_argument("--repair-citations", action="store_true", help="引用未读原文时最多回读修订一次，仍计入同一预算")
            ask.add_argument(
                "--review-answer", action="store_true", help="额外一次需求覆盖与逐篇证据检查，计入同一预算；实验功能"
            )
            ask.add_argument("--no-upstream", action="store_true", help="关闭清单/Hooks/原派发器，供对照")
            ask.add_argument("--no-dispatch", action="store_true", help="仅关闭原派发器，保留清单和Hooks")
            ask.add_argument("--workspace", type=Path, help="开启限定目录的原文件工具及Bash（Bash不构成OS沙箱）")
            ask.add_argument("--hooks-config", type=Path)
            ask.add_argument("--mcp-config", type=Path)
            ask.add_argument("--allow-tool", action="append", default=[], help="允许指定需授权的工具名，仅本次进程")
            ask.add_argument("--yes", action="store_true", help="允许已注册工具的执行/写入操作，仍受计划模式限制")
            plan = ask.add_mutually_exclusive_group()
            plan.add_argument("--plan", action="store_true", help="只读调查并提出计划")
            plan.add_argument("--approve-plan", action="store_true", help="批准已保存的计划并继续")
    memory = sub.add_parser("memory", help="显式管理研究笔记，不自动从评测学习")
    memory.add_argument("action", choices=["put", "get", "list", "delete"])
    memory.add_argument("--db", type=Path, default=Path(".evidencedesk/memory.sqlite"))
    memory.add_argument("--owner", default="local")
    memory.add_argument("--name")
    memory.add_argument("--text")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "undo":
            from .runtime import UndoTool

            result = UndoTool(args.workspace.resolve()).execute()
            _emit({"result": result})
            return 1 if result.startswith(("Refused", "Error")) else 0
        if args.command == "serve":
            from .web import serve

            return serve(
                args.index,
                args.shell_config,
                args.port,
                args.hooks_config,
                args.mcp_config,
                args.allow_tool,
                not args.no_dispatch,
                model=args.model,
            )
        if args.command == "prepare":
            from .dataset import prepare_qasper

            _emit(
                prepare_qasper(
                    output_dir=args.output_dir,
                    papers=args.papers,
                    questions=args.questions,
                    include_holdout=args.include_holdout,
                    review_overrides=args.review_overrides,
                )
            )
            return 0
        if args.command == "figures":
            from .visual import prepare_visual_catalog

            _emit(prepare_visual_catalog(args.corpus, args.index / "visuals", args.regions), args.output)
            return 0
        if args.command == "memory":
            from .memory import MemoryStore

            memory = MemoryStore(args.db)
            if args.action != "list" and not args.name:
                raise ValueError("--name is required for put/get/delete")
            if args.action == "put":
                result = memory.put(args.owner, args.name, args.text)
            elif args.action == "get":
                result = memory.get(args.owner, args.name)
            elif args.action == "delete":
                result = {"deleted": memory.delete(args.owner, args.name)}
            else:
                result = memory.list(args.owner)
            _emit(result)
            return 0
        values = configuration(args.shell_config)
        from .index import KnowledgeBase

        if args.command != "ingest":
            KnowledgeBase.require_published(args.index)
        embedder = make_embedder(values, args.backend, args.embedding_model)
        kb = KnowledgeBase(
            args.index, embedder, reranker=make_reranker(values, args.index) if args.command not in {"ingest", "info"} else None
        )
        if args.command == "ingest":
            from .documents import chunk_documents, load_documents

            documents = [doc for path in args.sources for doc in load_documents(path)]
            chunks = chunk_documents(documents, max_tokens=args.chunk_tokens)
            profile, texts = {"kind": "original"}, None
            if args.contexts or args.structure_only:
                from dataclasses import asdict

                from .contextual import retrieval_texts

                contexts = json.loads(args.contexts.read_text()) if args.contexts else None
                texts = retrieval_texts([asdict(c) for c in chunks], contexts)
                profile = {
                    "kind": "contextual" if contexts is not None else "structure",
                    "contexts_sha256": hashlib.sha256(args.contexts.read_bytes()).hexdigest() if args.contexts else None,
                }
            if args.default_reranker:
                from .reranking import DEFAULT_MODEL, DEFAULT_REVISION

                revision = args.reranker_revision or (DEFAULT_REVISION if args.default_reranker == DEFAULT_MODEL else None)
                if not revision:
                    raise ValueError("Custom default reranker requires --reranker-revision")
                profile.update(default_reranker=args.default_reranker, default_reranker_revision=revision)
            elif args.reranker_revision:
                raise ValueError("--reranker-revision requires --default-reranker")
            result = kb.build(chunks, texts, profile)
            result.update(documents=len(documents), chunks=len(chunks), embedding_backend=args.backend)
        elif args.command == "search":
            result = {"results": kb.search(args.question, args.top_k, args.doc_id, args.mode), "embedding_backend": args.backend}
        elif args.command == "info":
            result = {"documents": kb.list_documents(), "embedding_backend": args.backend}
        else:
            from .research import ResearchRunner

            config = ResearchConfig.from_values(values, args.model)
            config.timeout = args.request_timeout
            config.max_output_tokens = args.max_output_tokens
            limits = {
                "doc_id": args.doc_id,
                "max_rounds": args.max_rounds,
                "max_calls": args.max_calls,
                "max_seconds": args.max_seconds,
                "max_total_tokens": args.max_total_tokens,
                "max_output_tokens": args.max_output_tokens,
                "top_k": args.top_k,
            }
            if args.max_tool_calls is not None:
                limits["max_tool_calls"] = args.max_tool_calls
            if args.command == "team":
                from .team import TeamResearchRunner

                team_limits = {k: v for k, v in limits.items() if k not in {"doc_id", "max_rounds"}}
                result = TeamResearchRunner(kb, config.make_llm, **team_limits).run(args.question, args.doc_ids)
                result["embedding_backend"] = args.backend
            elif args.command == "compare":
                # Separate instances and empty histories prevent cross-arm answer leakage.
                result = {
                    "generation_model": config.model,
                    "embedding_backend": args.backend,
                    "comparison": {},
                    "note": "Single-task comparison, not benchmark accuracy",
                }
                for mode in ["fixed", "agent"]:
                    result["comparison"][mode] = ResearchRunner(
                        kb, config.make_llm(), mode=mode, query_rewrite=args.rewrite_query, **limits
                    ).run(args.question)
            else:
                limits["upstream_features"] = not (args.basic_tools or args.no_upstream)
                limits["citation_repair"] = args.repair_citations
                limits["answer_review"] = args.review_answer
                limits["query_rewrite"] = args.rewrite_query
                limits["memory_enabled"] = not args.no_memory
                limits["memory_owner"] = args.owner
                if args.no_memory and args.recall:
                    raise ValueError("--recall cannot be combined with --no-memory")
                if not limits["upstream_features"] and any((args.workspace, args.hooks_config, args.mcp_config)):
                    raise ValueError("Workspace/Hooks/MCP options require upstream integration")
                if not args.basic_tools:
                    from .memory import MemoryStore

                    limits.update(
                        model_factories=config.tool_factories(values),
                        memory_store=MemoryStore(args.memory_db),
                        memory_owner=args.owner,
                    )
                    if (args.index / "visuals" / "catalog.json").exists():
                        from .visual import VisualStore

                        limits["visual_store"] = VisualStore(args.index / "visuals")
                if not args.basic_tools and not args.no_upstream:
                    from ..hooks import load_hooks
                    from ..mcp import load_mcp_tools
                    from .research import _ResearchPermission

                    permission = _ResearchPermission(allow_all=args.yes)
                    permission._always.update(args.allow_tool)
                    limits.update(
                        upstream_features=True,
                        workspace_root=args.workspace,
                        permission=permission,
                        _allow_dispatch=not args.no_dispatch,
                        hooks=load_hooks(args.hooks_config) if args.hooks_config else None,
                        mcp_tools=load_mcp_tools(args.mcp_config) if args.mcp_config else [],
                    )
                if args.session and args.session.exists():
                    restore_limits = {k: v for k, v in limits.items() if k != "doc_id" or v is not None}
                    runner = ResearchRunner.load(args.session, kb, config.make_llm(), mode=args.mode, **restore_limits)
                else:
                    runner = ResearchRunner(kb, config.make_llm(), mode=args.mode, **limits)
                if args.plan:
                    if not runner.upstream_features or runner.mode != "agent":
                        raise ValueError("--plan requires upstream integration")
                    runner.agent.plan_mode = True
                elif args.approve_plan:
                    runner.agent.plan_mode = False
                if args.recall:
                    from .memory import MemoryStore

                    versions = runner._source_versions()
                    notes = MemoryStore(args.memory_db).recall(args.owner, args.recall, versions)
                    runner.state["recalled_notes"] = [
                        {"name": n["name"], "text": n["text"], "sources": n["sources"]} for n in notes
                    ]
                result = runner.run(args.question)
                result["embedding_backend"] = args.backend
                if args.session:
                    runner.save(args.session)
        _emit(result, args.output)
        if args.command == "compare" and any(
            arm.get("status") not in ("ok", "insufficient_evidence", "needs_clarification")
            for arm in result["comparison"].values()
        ):
            return 1
        if args.command == "ask" and result.get("status") not in (
            "ok",
            "insufficient_evidence",
            "needs_clarification",
            "planned",
            "operation_complete",
        ):
            return 1
        if args.command == "team" and result.get("status") != "ok":
            return 1
        return 0
    except (ValueError, FileNotFoundError) as exc:
        print(f"Configuration/data error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - sanitize provider exceptions at the CLI boundary
        # Provider errors may contain request headers or private snippets: do not echo them.
        print(f"Operation failed ({type(exc).__name__}); check configuration and the saved task trace.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
