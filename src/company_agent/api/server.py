"""FastAPI 后端服务与 SSE 实时节点流推送（L2 业务级注释）。

核心工程设计：
    1. **Lifespan 单例托管**：服务启动时一次性加载本地 GPU `BGE-M3` + `bge-reranker-v2-m3` + Milvus + EntityResolver，
       避免每次 HTTP 请求重复加载模型（单次加载 ~3s，常驻推理仅 ~15–260ms）；服务关闭时自动释放显存与 Milvus 句柄；
    2. **双接口模式**：
       - `POST /api/query`：返回完整结构化 JSON（答案、SQL、Python 沙箱计算、Citation 与节点 Trace）；
       - `POST /api/stream`：通过 **SSE（Server-Sent Events）** 实时推送 LangGraph 每个节点的完成事件与最终报告，
         消除复杂多跳查询 15–20 秒等待期的白屏焦虑；
    3. **依赖注入可测性**：`create_app(orchestrator=..., resolver=...)` 支持测试时注入轻量替身，毫秒级跑通全套 API 单测。
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Any, Iterator

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from company_agent.agent import CompanyAgentOrchestrator
from company_agent.config import Settings, get_settings
from company_agent.ingestion import TrustedDocumentPipeline
from company_agent.models import create_embedder, create_llm_client, create_reranker
from company_agent.rag import HybridRetriever, MilvusStore
from company_agent.research import DeepResearchOrchestrator
from company_agent.storage import StateStore
from company_agent.tools import EnterpriseAnalyticsTools, EntityResolver


class ChatTurn(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., max_length=6000)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000, description="用户企业智能分析问题")
    chat_id: str | None = Field(default=None, max_length=64, description="所属会话 ID（用于可观测性与持久化关联）")
    history: list[ChatTurn] = Field(default_factory=list, description="多轮对话历史上下文")
    active_doc_ids: list[str] = Field(default_factory=list, description="用户显式勾选纳入分析的隔离上传文档 ID 列表")
    max_retries: int = Field(default=1, ge=0, le=2, description="CRAG 证据反思最大重试次数")


class MessageSaveRequest(BaseModel):
    msg_id: str = Field(..., min_length=1, max_length=64)
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(default="")
    meta: dict[str, Any] = Field(default_factory=dict)
    title: str | None = Field(default=None, max_length=120)


class FeedbackRequest(BaseModel):
    msg_id: str = Field(..., min_length=1, max_length=64)
    chat_id: str = Field(..., min_length=1, max_length=64)
    rating: int | None = Field(default=None, ge=0, le=1, description="1=点赞, 0=点踩, None=取消反馈")
    question: str = Field(default="", max_length=1000)
    answer_preview: str = Field(default="", max_length=500)
    query_type: str = Field(default="", max_length=64)
    sql_executed: str | None = Field(default=None)
    latency_ms: float | None = Field(default=None)


class ResearchStartRequest(BaseModel):
    company_query: str = Field(..., min_length=1, max_length=200)
    perspective: str = Field(default="商务合作尽调", max_length=64)
    start_year: int = Field(default=2019, ge=1990, le=2025)
    end_year: int = Field(default=2024, ge=1990, le=2025)
    custom_focus: str = Field(default="", max_length=500)
    active_doc_ids: list[str] = Field(default_factory=list)


class ResearchResumeRequest(BaseModel):
    thread_id: str = Field(..., min_length=1, max_length=64)
    approved_tasks: list[dict[str, Any]] = Field(default_factory=list)
    custom_instructions: str = Field(default="", max_length=800)


def create_app(
    *,
    orchestrator: CompanyAgentOrchestrator | None = None,
    resolver: EntityResolver | None = None,
    state_store: StateStore | None = None,
    doc_pipeline: TrustedDocumentPipeline | None = None,
    research_orchestrator: DeepResearchOrchestrator | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    """构建 CompanyAgent FastAPI 应用（支持生产 Lifespan 单例与测试依赖注入）。"""
    cfg = settings or get_settings()
    store_db = state_store or StateStore()
    runtime: dict[str, Any] = {
        "orchestrator": orchestrator,
        "resolver": resolver,
        "state_store": store_db,
        "doc_pipeline": doc_pipeline,
        "research_orchestrator": research_orchestrator,
        "managed_resources": [],
    }

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if runtime["resolver"] is None:
            runtime["resolver"] = EntityResolver(cfg)
        if runtime["orchestrator"] is None:
            llm = create_llm_client(cfg)
            store = MilvusStore(cfg)
            embedder = create_embedder(cfg)
            reranker = create_reranker(cfg)
            retriever = HybridRetriever(store=store, embedder=embedder, reranker=reranker, settings=cfg)
            runtime["orchestrator"] = CompanyAgentOrchestrator(
                llm=llm,
                retriever=retriever,
                resolver=runtime["resolver"],
                state_store=store_db,
                settings=cfg,
            )
            if runtime["doc_pipeline"] is None:
                runtime["doc_pipeline"] = TrustedDocumentPipeline(
                    retriever=retriever,
                    state_store=store_db,
                    resolver=runtime["resolver"],
                    settings=cfg,
                )
            if runtime["research_orchestrator"] is None:
                runtime["research_orchestrator"] = DeepResearchOrchestrator(
                    llm=llm,
                    retriever=retriever,
                    resolver=runtime["resolver"],
                    state_store=store_db,
                    settings=cfg,
                )
            runtime["managed_resources"] = [reranker, embedder, store]
        try:
            yield
        finally:
            for res in runtime["managed_resources"]:
                if hasattr(res, "unload"):
                    res.unload()
                elif hasattr(res, "close"):
                    res.close()

    app = FastAPI(
        title="CompanyAgent API",
        description="面向 A 股上市公司的多源异构企业智能分析与商业决策辅助 Agentic RAG 后端服务",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "project": cfg.project.get("name", "CompanyAgent"),
            "llm_provider": cfg.llm.active_provider_name,
            "embedding_backend": cfg.embedding.active_backend,
            "reranker_backend": cfg.reranker.active_backend,
            "milvus_mode": "standalone" if cfg.milvus.resolve_uri().startswith("http") else "lite",
        }

    @app.get("/api/companies")
    def search_companies(
        q: str = Query(..., min_length=1, description="股票代码、简称、全称或历史曾用名"),
        limit: int = Query(default=8, ge=1, le=20),
    ) -> dict[str, Any]:
        res_obj: EntityResolver = runtime["resolver"]
        matches = res_obj.resolve(q, limit=limit)
        return {"query": q, "count": len(matches), "companies": [m.to_summary_dict() for m in matches]}

    @app.get("/api/company/{stock_code}/panorama")
    def company_panorama(
        stock_code: str,
        start_year: int = Query(default=2018, ge=1990, le=2025),
        end_year: int = Query(default=2025, ge=1990, le=2026),
    ) -> dict[str, Any]:
        """毫秒级返回任意 A 股公司的多维全景画像（财务趋势 + 招聘/同行基准 + 空间布局，零 LLM 消耗）。"""
        res_obj: EntityResolver = runtime["resolver"]
        profile = res_obj.get_by_code(stock_code)
        if not profile:
            raise HTTPException(status_code=404, detail=f"未找到股票代码 {stock_code} 对应的上市公司。")
        analytics = EnterpriseAnalyticsTools(cfg)
        return {
            "profile": profile.to_summary_dict(),
            "financials": analytics.get_financial_snapshot(
                profile.stock_code, start_year=start_year, end_year=min(end_year, 2025)
            ),
            "recruitment": analytics.get_recruitment_profile(
                profile.stock_code, start_year=start_year, end_year=end_year
            ),
            "spatial": analytics.get_spatial_profile(profile.stock_code),
        }

    @app.get("/api/chats")
    def list_chats(limit: int = Query(default=40, ge=1, le=100)) -> dict[str, Any]:
        db: StateStore = runtime["state_store"]
        return {"conversations": db.list_conversations(limit=limit)}

    @app.get("/api/chats/{chat_id}")
    def get_chat(chat_id: str) -> dict[str, Any]:
        db: StateStore = runtime["state_store"]
        return {"chat_id": chat_id, "messages": db.get_conversation_messages(chat_id)}

    @app.post("/api/chats/{chat_id}/messages")
    def save_chat_message(chat_id: str, req: MessageSaveRequest) -> dict[str, Any]:
        db: StateStore = runtime["state_store"]
        db.upsert_message(
            chat_id=chat_id,
            msg_id=req.msg_id,
            role=req.role,
            content=req.content,
            meta=req.meta,
            title=req.title,
        )
        return {"ok": True, "chat_id": chat_id, "msg_id": req.msg_id}

    @app.delete("/api/chats/{chat_id}")
    def remove_chat(chat_id: str) -> dict[str, Any]:
        db: StateStore = runtime["state_store"]
        deleted = db.delete_conversation(chat_id)
        return {"ok": True, "deleted": deleted}

    @app.post("/api/feedback")
    def record_feedback(req: FeedbackRequest) -> dict[str, Any]:
        db: StateStore = runtime["state_store"]
        if req.rating is None:
            db.delete_feedback(req.msg_id)
            return {"ok": True, "action": "deleted"}
        db.upsert_feedback(
            msg_id=req.msg_id,
            chat_id=req.chat_id,
            rating=req.rating,
            question=req.question,
            answer_preview=req.answer_preview,
            query_type=req.query_type,
            sql_executed=req.sql_executed,
            latency_ms=req.latency_ms,
        )
        return {"ok": True, "action": "saved", "rating": req.rating}

    @app.get("/api/observability/summary")
    def observability_summary() -> dict[str, Any]:
        db: StateStore = runtime["state_store"]
        return db.get_observability_summary()

    # ------------------------------------------------------------------
    # Phase 7：可信动态文档入库（BYOD）与跨源对账管理端点
    # ------------------------------------------------------------------
    @app.post("/api/documents/upload")
    async def upload_document(
        file: UploadFile = File(...),
        stock_code: str | None = Form(default=None),
        report_year: int | None = Form(default=None),
        session_id: str = Form(default="default"),
    ) -> dict[str, Any]:
        pipeline: TrustedDocumentPipeline | None = runtime.get("doc_pipeline")
        if pipeline is None:
            raise HTTPException(status_code=503, detail="文档解析流水线尚未初始化。")
        content = await file.read()
        try:
            record = pipeline.ingest_pdf_bytes(
                filename=file.filename or "uploaded.pdf",
                content=content,
                stock_code_hint=(stock_code or "").strip() or None,
                report_year_hint=report_year,
                session_id=session_id,
            )
            return record
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"文档解析入库失败：{exc}") from exc

    @app.get("/api/documents")
    def list_documents(limit: int = Query(default=50, ge=1, le=100)) -> dict[str, Any]:
        db: StateStore = runtime["state_store"]
        return {"documents": db.list_documents(limit=limit)}

    @app.get("/api/documents/{doc_id}")
    def get_document(doc_id: str) -> dict[str, Any]:
        db: StateStore = runtime["state_store"]
        rec = db.get_document(doc_id)
        if not rec:
            raise HTTPException(status_code=404, detail=f"未找到文档 {doc_id}")
        return rec

    @app.delete("/api/documents/{doc_id}")
    def delete_document(doc_id: str) -> dict[str, Any]:
        pipeline: TrustedDocumentPipeline | None = runtime.get("doc_pipeline")
        if pipeline is not None:
            deleted = pipeline.delete_document(doc_id)
        else:
            db: StateStore = runtime["state_store"]
            deleted = db.delete_document(doc_id) is not None
        return {"ok": True, "deleted": deleted}

    # ------------------------------------------------------------------
    # Phase 8：Deep Research 多专家并行尽调与 HITL 断点恢复端点
    # ------------------------------------------------------------------
    @app.post("/api/research/start")
    def start_deep_research(req: ResearchStartRequest) -> dict[str, Any]:
        dr: DeepResearchOrchestrator | None = runtime.get("research_orchestrator")
        if dr is None:
            raise HTTPException(status_code=503, detail="Deep Research 引擎尚未初始化。")
        try:
            return dr.start_research(
                req.company_query,
                perspective=req.perspective,
                start_year=req.start_year,
                end_year=req.end_year,
                custom_focus=req.custom_focus,
                active_doc_ids=req.active_doc_ids,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"启动深度尽调失败：{exc}") from exc

    @app.post("/api/research/resume")
    def resume_deep_research(req: ResearchResumeRequest) -> dict[str, Any]:
        dr: DeepResearchOrchestrator | None = runtime.get("research_orchestrator")
        if dr is None:
            raise HTTPException(status_code=503, detail="Deep Research 引擎尚未初始化。")
        try:
            return dr.resume_research(
                req.thread_id,
                approved_tasks=req.approved_tasks,
                custom_instructions=req.custom_instructions,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"恢复并行尽调失败：{exc}") from exc

    @app.get("/api/research/{thread_id}")
    def get_deep_research(thread_id: str) -> dict[str, Any]:
        dr: DeepResearchOrchestrator | None = runtime.get("research_orchestrator")
        if dr is None:
            raise HTTPException(status_code=503, detail="Deep Research 引擎尚未初始化。")
        res = dr.get_research_result(thread_id)
        if not res:
            raise HTTPException(status_code=404, detail=f"未找到尽调任务 {thread_id}")
        return res

    @app.post("/api/query")
    def query_agent(req: QueryRequest) -> dict[str, Any]:
        orch: CompanyAgentOrchestrator = runtime["orchestrator"]
        db: StateStore = runtime["state_store"]
        history_payload = [m.model_dump() for m in req.history[-8:]]
        try:
            invoke_kwargs: dict[str, Any] = {"history": history_payload, "max_retries": req.max_retries}
            if req.active_doc_ids:
                invoke_kwargs["active_doc_ids"] = req.active_doc_ids
            result = orch.invoke(req.question, **invoke_kwargs)
            tool_tr = next((t for t in result.trace if t.get("node") == "execute_tools"), None)
            plan_tr = next((t for t in result.trace if t.get("node") == "understand_and_plan"), None)
            db.record_query_trace(
                chat_id=req.chat_id,
                question=req.question,
                query_type=result.query_type,
                latency_ms=result.latency_ms,
                tool_latency_ms=tool_tr.get("latency_ms") if tool_tr else None,
                parallel_tools=bool(tool_tr.get("parallel_tools", True)) if tool_tr else True,
                total_tokens=result.total_tokens,
                retry_count=result.retry_count,
                active_tools=plan_tr.get("active_tools", []) if plan_tr else [],
            )
            return asdict(result)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Agent execution error: {exc}") from exc

    @app.post("/api/stream")
    def stream_agent(req: QueryRequest) -> StreamingResponse:
        orch: CompanyAgentOrchestrator = runtime["orchestrator"]
        db: StateStore = runtime["state_store"]
        history_payload = [m.model_dump() for m in req.history[-8:]]

        def _event_gen() -> Iterator[str]:
            tool_latency_ms: float | None = None
            parallel_tools = True
            active_tools: list[str] = []
            retry_count = 0
            final_qtype = "deep_decision"
            total_latency_ms = 0.0
            try:
                stream_kwargs: dict[str, Any] = {"history": history_payload, "max_retries": req.max_retries}
                if req.active_doc_ids:
                    stream_kwargs["active_doc_ids"] = req.active_doc_ids
                for evt in orch.stream_events(req.question, **stream_kwargs):
                    if evt.get("event") == "node_complete":
                        node = evt.get("node")
                        tr = evt.get("trace") or {}
                        if node == "understand_and_plan":
                            active_tools = tr.get("active_tools") or []
                            final_qtype = tr.get("query_type", final_qtype)
                        elif node == "execute_tools":
                            tool_latency_ms = tr.get("latency_ms")
                            parallel_tools = bool(tr.get("parallel_tools", True))
                        elif node == "rewrite_and_retry":
                            retry_count = int(tr.get("retry_count", retry_count + 1))
                        if evt.get("final_answer") is not None:
                            final_qtype = evt.get("query_type", final_qtype)
                            total_latency_ms = float(evt.get("total_latency_ms") or 0.0)
                    yield f"data: {json.dumps(evt, ensure_ascii=False)}\n\n"

                db.record_query_trace(
                    chat_id=req.chat_id,
                    question=req.question,
                    query_type=final_qtype,
                    latency_ms=total_latency_ms,
                    tool_latency_ms=tool_latency_ms,
                    parallel_tools=parallel_tools,
                    retry_count=retry_count,
                    active_tools=active_tools,
                )
                yield f"data: {json.dumps({'event': 'done'}, ensure_ascii=False)}\n\n"
            except Exception as exc:
                yield f"data: {json.dumps({'event': 'error', 'message': str(exc)}, ensure_ascii=False)}\n\n"

        return StreamingResponse(_event_gen(), media_type="text/event-stream")

    return app


# 供 `uv run uvicorn company_agent.api.server:app --reload` 直接启动的默认实例
app = create_app()
