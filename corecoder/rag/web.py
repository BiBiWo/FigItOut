"""Local-only research demo; sessions persist at completed turn boundaries."""

import asyncio
import hashlib
import json
import re
import shutil
import threading
import uuid
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .index import IndexNotBuiltError
from .research import ResearchRunner


class SessionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    doc_id: str | None = None
    mode: str = "agent"
    plan_mode: bool = False


class PlanInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool


class QuestionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=20000)
    model: str = Field(default="default", max_length=32)


class CompactInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str = Field(default="default", max_length=32)


class MemoryInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=12000)
    source_doc_ids: list[str] = Field(default_factory=list, max_length=10)


class MemoryDelete(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=200)


def create_app(kb, llm_factory, session_dir=Path(".evidencedesk/web_sessions"), runner_options=None, model_choices=None):
    app = FastAPI(title="EvidenceDesk", docs_url=None, redoc_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])
    directory = Path(session_dir)
    directory.mkdir(parents=True, exist_ok=True)
    active, guard = set(), threading.Lock()
    workers = set()
    limits = {
        "max_calls": 20,
        "max_rounds": 12,
        "max_tool_calls": 36,
        "max_seconds": 300,
        "max_total_tokens": 120000,
        "max_output_tokens": 2048,
        "memory_owner": "local",
    }
    options = {**limits, **(runner_options or {})}
    choices = {"default": {"name": "服务默认", "factory": llm_factory}, **(model_choices or {})}

    @app.middleware("http")
    async def same_origin(request: Request, call_next):
        origin = request.headers.get("origin")
        if origin and urlparse(origin).netloc != request.headers.get("host"):
            from fastapi.responses import JSONResponse

            return JSONResponse({"detail": "Cross-origin access denied"}, status_code=403)
        return await call_next(request)

    def path_for(session_id):
        if not re.fullmatch(r"[a-f0-9]{32}", session_id):
            raise HTTPException(404, "Unknown session")
        path = directory / f"{session_id}.json"
        if not path.is_file():
            raise HTTPException(404, "Unknown session")
        return path

    @app.get("/")
    def home():
        return FileResponse(Path(__file__).with_name("web.html"))

    @app.get("/web.js")
    def javascript():
        return FileResponse(Path(__file__).with_name("web.js"), media_type="text/javascript")

    @app.get("/web.css")
    def stylesheet():
        return FileResponse(Path(__file__).with_name("web.css"), media_type="text/css")

    @app.get("/api/documents")
    def documents():
        try:
            return {"documents": kb.list_documents()}
        except IndexNotBuiltError:
            raise HTTPException(503, "找不到论文索引，请先运行 figitout ingest 并核对 --index 路径。") from None

    @app.get("/api/models")
    def models():
        return {
            "models": [{"id": key, "name": value["name"]} for key, value in choices.items()],
            "limits": {key: options[key] for key in limits if key != "memory_owner"},
        }

    def memory_context():
        store = options.get("memory_store") if options.get("memory_enabled", True) else None
        return store, options.get("memory_owner", "local")

    @app.get("/api/memory")
    def memories():
        from .memory import current_source_versions

        store, owner = memory_context()
        versions = current_source_versions(kb) if store is not None else {}
        notes = (
            [{**n, "stale": any(versions.get(k) != v for k, v in n["sources"].items())} for n in store.list(owner)[:100]]
            if store is not None
            else []
        )
        return {"enabled": store is not None, "notes": notes}

    @app.post("/api/memory")
    def save_memory(body: MemoryInput):
        from .memory import current_source_versions

        store, owner = memory_context()
        if store is None:
            raise HTTPException(403, "Long-term memory is disabled")
        versions = current_source_versions(kb)
        if any(doc not in versions for doc in body.source_doc_ids):
            raise HTTPException(422, "Unknown source document")
        sources = {doc: versions[doc] for doc in body.source_doc_ids}
        for doc in body.source_doc_ids:
            if "pdf:" + doc in versions:
                sources["pdf:" + doc] = versions["pdf:" + doc]
        try:
            return store.put(owner, body.name.strip(), body.text, sources)
        except ValueError:
            raise HTTPException(422, "Memory name and text must be nonempty") from None

    @app.delete("/api/memory")
    def delete_memory(body: MemoryDelete):
        store, owner = memory_context()
        if store is None:
            raise HTTPException(403, "Long-term memory is disabled")
        try:
            return {"deleted": store.delete(owner, body.name.strip())}
        except ValueError:
            raise HTTPException(422, "Memory name must be nonempty") from None

    @app.post("/api/sessions")
    def new_session(body: SessionInput):
        if body.mode not in ("agent", "fixed"):
            raise HTTPException(422, "Unsupported mode")
        if body.doc_id and body.doc_id not in {d["doc_id"] for d in kb.list_documents()}:
            raise HTTPException(422, "Unknown document")
        runner = ResearchRunner(kb, llm_factory(), doc_id=body.doc_id, mode=body.mode, **options)
        if body.plan_mode and (not runner.upstream_features or runner.mode != "agent"):
            raise HTTPException(422, "Planning requires the integrated Agent mode")
        runner.agent.plan_mode = body.plan_mode
        session_id = uuid.uuid4().hex
        runner.save(directory / f"{session_id}.json")
        return {
            "session_id": session_id,
            "mode": body.mode,
            "doc_id": body.doc_id,
            "runtime": {"plan_mode": runner.agent.plan_mode, "tasks": []},
        }

    @app.post("/api/sessions/{session_id}/plan")
    def plan(session_id: str, body: PlanInput):
        path = path_for(session_id)
        with guard:
            if session_id in active:
                raise HTTPException(409, "Session is running")
            active.add(session_id)
        try:
            runner = ResearchRunner.load(path, kb, llm_factory(), **options)
            if not runner.upstream_features or runner.mode != "agent":
                raise HTTPException(422, "Planning requires the integrated Agent mode")
            runner.agent.plan_mode = body.enabled
            runner.save(path)
            return {"plan_mode": body.enabled, "tasks": runner.agent._todo._tasks}
        except (ValueError, OSError):
            raise HTTPException(409, "Session cannot be restored") from None
        finally:
            with guard:
                active.discard(session_id)

    @app.get("/api/sessions/{session_id}")
    def session(session_id: str):
        path = path_for(session_id)
        with guard:
            if session_id in active:
                raise HTTPException(409, "Session is running")
        try:
            runner = ResearchRunner.load(path, kb, llm_factory(), **options)
            turns = runner.message_turns()
            messages = [
                {"role": m["role"], "content": m["content"], "turn": turns.get(i)}
                for i, m in enumerate(runner.agent.messages)
                if m["role"] in ("user", "assistant") and m.get("content")
            ]
            last = next((m for m in reversed(messages) if m["role"] == "assistant"), {})
            citation_status, citations, invalid = runner._citation_result(last.get("content", ""), turn=last.get("turn"))
            return {
                "session_id": session_id,
                "state": runner.state,
                "mode": runner.mode,
                "doc_id": runner.doc_id,
                "runtime": {
                    "plan_mode": runner.agent.plan_mode,
                    "tasks": runner.agent._todo._tasks if runner.agent._todo else [],
                },
                "citations": citations,
                "citation_status": citation_status,
                "invalid_citations": invalid,
                "messages": messages,
                "turn": last.get("turn"),
            }
        except (ValueError, OSError):
            raise HTTPException(409, "Session cannot be restored; create a new session") from None

    @app.post("/api/sessions/{session_id}/compact")
    async def compact(session_id: str, body: CompactInput):
        path = path_for(session_id)
        if body.model not in choices:
            raise HTTPException(422, "Unsupported model")
        with guard:
            if session_id in active:
                raise HTTPException(409, "Session is running")
            if len(active) >= 2:
                raise HTTPException(429, "Two research tasks are already running")
            active.add(session_id)
        operation_id = uuid.uuid4().hex

        def work():
            try:
                compact_options = {
                    **options,
                    "max_calls": min(options["max_calls"], 3),
                    "max_seconds": min(options["max_seconds"], 90),
                    "max_total_tokens": min(options["max_total_tokens"], 30000),
                    "max_output_tokens": min(options["max_output_tokens"], 1024),
                }
                runner = ResearchRunner.load(path, kb, choices[body.model]["factory"](), **compact_options)
                result = runner.compact_history()
                if result["status"] == "compacted":
                    shutil.copyfile(path, directory / f"{session_id}.{operation_id}.before-compact.json")
                    runner.save(path)
                result.update(operation_id=operation_id, model=body.model, model_name=choices[body.model]["name"])
                record = directory / f"{session_id}.{operation_id}.compact.json"
                temp = record.with_suffix(".tmp")
                temp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
                temp.replace(record)
                return result
            except (ValueError, OSError):
                raise HTTPException(409, "压缩失败，已保留原始记录或快照。请恢复会话后重试。") from None
            finally:
                with guard:
                    active.discard(session_id)

        task = asyncio.create_task(asyncio.to_thread(work))
        workers.add(task)
        task.add_done_callback(workers.discard)
        return await asyncio.shield(task)

    @app.get("/api/sessions/{session_id}/citations/{chunk_id}")
    def citation(session_id: str, chunk_id: str, turn: int | None = None):
        path = path_for(session_id)
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,160}", chunk_id):
            raise HTTPException(404, "Invalid citation ID")
        with guard:
            if session_id in active:
                raise HTTPException(409, "研究仍在运行，请完成后再查看来源。")
        try:
            runner = ResearchRunner.load(path, kb, llm_factory(), **options)
            # Older clients only supply a chunk ID. Prefer its latest accepted occurrence.
            if turn is None:
                turn = next(
                    (i for i in range(len(runner.citation_turns), 0, -1) if chunk_id in runner.citation_turns[i - 1]["sources"]),
                    None,
                )
            if turn is not None:
                if not 1 <= turn <= len(runner.citation_turns):
                    raise HTTPException(404, "未知的回答。")
                _, citations, _ = runner._citation_result(f"[[{chunk_id}]]", turn=turn)
                if not citations:
                    raise HTTPException(404, "该引用未通过本轮来源校验。")
                return citations[0]

            # Legacy sessions predate per-answer validation records.
            turns = runner.message_turns()
            was_cited = any(
                i not in turns and message.get("role") == "assistant" and f"[[{chunk_id}]]" in (message.get("content") or "")
                for i, message in enumerate(runner.agent.messages)
            )
            if chunk_id in runner.evidence and not was_cited and not runner.citation_turns:
                # Compression records retain citation provenance after older messages disappear.
                for record in directory.glob(f"{session_id}.*.compact.json"):
                    try:
                        if record.stat().st_size > 1_000_000:
                            continue
                        saved = json.loads(record.read_text())
                        if (
                            isinstance(saved, dict)
                            and saved.get("status") == "compacted"
                            and chunk_id in saved.get("cited_ids", [])
                        ):
                            was_cited = True
                            break
                    except (OSError, ValueError, TypeError):
                        continue
            if chunk_id not in runner.evidence or not was_cited:
                raise HTTPException(404, "该引用未在此会话中实际读取并引用，无法展示来源。")
            _, citations, _ = runner._citation_result(f"[[{chunk_id}]]", legacy_lookup=True)
            if not citations:
                raise HTTPException(404, "该引用未通过来源校验。")
            return citations[0]
        except (ValueError, OSError):
            raise HTTPException(409, "来源已变更或会话不可恢复，请重新读取原文。") from None

    @app.get("/api/sessions/{session_id}/figures/{visual_id}")
    def figure(session_id: str, visual_id: str):
        path = path_for(session_id)
        if not re.fullmatch(r"fig_[a-f0-9]{24}", visual_id):
            raise HTTPException(404, "Unknown figure")
        with guard:
            if session_id in active:
                raise HTTPException(409, "Session is running")
        try:
            from .citations import _evidence_hash
            from .visual import SOURCE_FIELDS

            if path.stat().st_size > 20_000_000:
                raise ValueError("Session too large")
            saved = json.loads(path.read_text())
            if not isinstance(saved, dict) or not isinstance(saved.get("evidence"), dict):
                raise TypeError("Invalid saved session")
            if saved.get("memory_owner", "local") != options.get("memory_owner", "local"):
                raise HTTPException(404, "Unknown session")
            store = options.get("visual_store")
            evidence = saved.get("evidence", {}).get(visual_id, {})
            if not isinstance(evidence, dict):
                raise TypeError("Invalid saved visual evidence")
            if evidence.get("kind") != "visual" or store is None:
                raise HTTPException(404, "Figure has not been read in this session")
            source = store.source(visual_id, kb, saved.get("doc_id"))
            if any(evidence.get(k) != source.get(k) for k in SOURCE_FIELDS) or _evidence_hash(evidence) != evidence.get(
                "evidence_hash"
            ):
                raise ValueError("Saved figure changed")
            return FileResponse(source["image"], media_type="image/png", headers={"Cache-Control": "private, no-cache"})
        except (ValueError, OSError, TypeError):
            raise HTTPException(409, "Figure source is unavailable or changed") from None

    @app.get("/api/sessions/{session_id}/citations/{chunk_id}/page")
    def citation_page(session_id: str, chunk_id: str, turn: int | None = None):
        cited = citation(session_id, chunk_id, turn)
        store = options.get("visual_store")
        if store is None:
            raise HTTPException(404, "当前资料没有可预览的PDF原页。")
        identifier = next(
            (
                key
                for key, row in store.records.items()
                if row["doc_id"] == cited["doc_id"]
                and row["page"] == cited.get("page")
                and row["source_version"] == cited["source_version"]
                and row["element_type"] == "page"
            ),
            None,
        )
        if identifier is None:
            raise HTTPException(404, "该引用没有对应的PDF原页。")
        try:
            original = store.source(identifier, kb, cited["doc_id"])
            return FileResponse(original["image"], media_type="image/png", headers={"Cache-Control": "private, no-cache"})
        except (ValueError, OSError):
            raise HTTPException(409, "PDF原件已变更或不可用，请重新导入。") from None

    @app.post("/api/sessions/{session_id}/ask")
    async def ask(session_id: str, body: QuestionInput):
        path = path_for(session_id)
        if not body.question.strip():
            raise HTTPException(422, "Question must not be blank")
        if body.model not in choices:
            raise HTTPException(422, "Unsupported model")
        selected = choices[body.model]
        with guard:
            if session_id in active:
                raise HTTPException(409, "Session is running")
            if len(active) >= 2:
                raise HTTPException(429, "Two research tasks are already running")
            active.add(session_id)
        try:
            runner = ResearchRunner.load(path, kb, selected["factory"](), **options)
        except Exception:  # noqa: BLE001 - sanitize provider and persistence errors at HTTP boundary
            with guard:
                active.discard(session_id)
            raise HTTPException(409, "Session cannot be restored; create a new session") from None

        run_id = uuid.uuid4().hex

        def work():
            try:
                previous_turn = len(runner.citation_turns)
                result = runner.run(body.question)
                result["turn"] = len(runner.citation_turns) if len(runner.citation_turns) > previous_turn else None
                result["run_id"] = run_id
                result.update(model=body.model, model_name=selected["name"])
                runner.save(path)
                # Do not put questions/evidence into a second independent event store.
                report = {
                    "run_id": run_id,
                    "status": result["status"],
                    "usage": result["usage"],
                    "trace": result["trace"],
                    "stop_reason": result["stop_reason"],
                    "model": body.model,
                    "model_name": selected["name"],
                }
                run_path = directory / f"{session_id}.{run_id}.run.json"
                temp = run_path.with_suffix(".tmp")
                temp.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
                temp.replace(run_path)
                # Small latest pointer; completed run records are never overwritten.
                pointer = path.with_suffix(".run.tmp")
                pointer.write_text(json.dumps({"run_id": run_id}), encoding="utf-8")
                pointer.replace(path.with_suffix(".run.json"))
                return result
            except Exception:  # noqa: BLE001 - sanitize provider and persistence errors at HTTP boundary
                return {"status": "error", "answer": "", "citations": [], "stop_reason": "Run or session persistence failed"}
            finally:
                with guard:
                    active.discard(session_id)

        # Own the worker outside the streaming generator: disconnect does not
        # cancel a provider call; the bounded run still persists and releases its slot.
        task = asyncio.create_task(asyncio.to_thread(work))
        workers.add(task)
        task.add_done_callback(workers.discard)

        def event(kind, value):
            return f"event: {kind}\ndata: {json.dumps(value, ensure_ascii=False)}\n\n"

        async def stream():
            cursor = 0
            yield event("started", {"session_id": session_id, "model": body.model, "model_name": selected["name"]})
            while not task.done():
                with runner._lock:
                    pending = list(runner.trace[cursor:])
                cursor += len(pending)
                for item in pending:
                    yield event("trace", item)
                yield ": keepalive\n\n"
                await asyncio.sleep(0.2)
            result = await task
            with runner._lock:
                pending = list(runner.trace[cursor:])
            for item in pending:
                yield event("trace", item)
            yield event("result", result)

        return StreamingResponse(
            stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        )

    return app


def serve(index, shell_config, port, hooks_config=None, mcp_config=None, allowed_tools=(), dispatch_enabled=True, model=None):
    if not 1 <= port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    import uvicorn

    from ..hooks import load_hooks
    from ..mcp import load_mcp_tools
    from .config import ResearchConfig, configuration, make_embedder, make_reranker
    from .index import KnowledgeBase
    from .memory import MemoryStore
    from .research import _ResearchPermission

    KnowledgeBase.require_published(index)
    values = configuration(shell_config)
    config = ResearchConfig.from_values(values, model)
    choices = {"default": config}
    for name in values.get("EVIDENCEDESK_WEB_MODELS", "").split(","):
        name = name.strip()
        if name and name != config.model:
            # Keep the saved browser selection stable when the list is reordered.
            key = hashlib.sha256(name.encode()).hexdigest()[:16]
            choices[key] = ResearchConfig.from_values(values, name)
    kb = KnowledgeBase(index, make_embedder(values), reranker=make_reranker(values, index))
    permission = _ResearchPermission()
    permission._always.update(allowed_tools)
    from .visual import VisualStore

    visual_store = VisualStore(index / "visuals") if (index / "visuals" / "catalog.json").exists() else None
    uvicorn.run(
        create_app(
            kb,
            config.make_llm,
            runner_options={
                "model_factories": config.tool_factories(values),
                "visual_store": visual_store,
                "citation_repair": True,
                "query_rewrite": True,
                "memory_store": MemoryStore(Path(".evidencedesk/memory.sqlite")),
                "memory_owner": values.get("EVIDENCEDESK_MEMORY_OWNER", "local"),
                "upstream_features": True,
                "permission": permission,
                "_allow_dispatch": dispatch_enabled,
                "hooks": load_hooks(hooks_config) if hooks_config else None,
                "mcp_tools": load_mcp_tools(mcp_config) if mcp_config else [],
            },
            model_choices={key: {"name": cfg.model, "factory": cfg.make_llm} for key, cfg in choices.items()},
        ),
        host="127.0.0.1",
        port=port,
        log_level="warning",
    )
    return 0
