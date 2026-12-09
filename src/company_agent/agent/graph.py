"""LangGraph 多源异构 Agentic RAG 核心状态机编排（L3 核心级注释）。

核心架构（Plan → Execute → CRAG Grade & Calc → Conditional Rewrite → Cross-Source Synthesis）：
    本模块使用 `langgraph.graph.StateGraph` 将 Phase 1–3 构建的全部能力编排为可观测、可反思、防死循环的智能体工作流：
    1. **Node 1 `understand_and_plan`**：
       先由 `EntityResolver`（<1ms 内存查表）精准识别问句中所有上市公司并归一化为 6 位 `stock_code`，
       再调用 LLM Planner 生成结构化 JSON `ExecutionPlan`，决定最小充分工具集（简单查找不触发多余重工具）。
    2. **Node 2 `execute_tools`**：
       根据 `ExecutionPlan` 调度 5 大异构数据源：
       - 方法论知识库（Milvus `methodology_kb` Hybrid+Rerank）
       - 年报事实库（Milvus `annual_reports_cleaned` Hybrid+Rerank + `stock_code` 标量过滤）
       - 招聘高频分析工具（DuckDB 预聚合热表 4ms + 行业基准对标）
       - 空间布局分析工具（DuckDB 注册/办公分离与同省产业集群）
       - Schema-Aware Text-to-SQL（949 列财务宽表多指标拆解 + 自纠错）
    3. **Node 3 `grade_and_verify`（CRAG 反思 + Python 沙箱计算）**：
       - 评估已召回证据充分性与置信度；
       - 提取所有数值计算需求交由 AST 安全沙箱 `run_safe_calc()` 确定性执行；
       - 决定是否需要触发条件边进入 `rewrite_and_retry`。
    4. **Node 4 `rewrite_and_retry`（条件反思重试节点）**：
       仅在 `is_sufficient == False` 且 `retry_count < max_retries`（默认上限 1 次，严格防死循环）时触发：
       使用 CRAG 改写后的专业检索词重新召回年报证据（若带代码过滤未命中则自动放宽过滤），合并去重后回流 Node 3 复检。
    5. **Node 5 `synthesize_report`**：
       按 STAR-V 商业决策规范综合全部多源证据、沙箱计算结果与跨源核验备注，输出强制附带精确 `[来源: ...]` Citation 的最终答案。

数据流向：
    `question` → `CompanyAgentOrchestrator.invoke()` → LangGraph 状态机流转 → `AgentResponse`（含答案、引用、SQL、沙箱计算、完整 Trace）。
"""

from __future__ import annotations

import concurrent.futures
import json
import time
from typing import Any, Callable, Iterator

from langgraph.graph import END, START, StateGraph

from company_agent.agent.markdown_utils import build_numbered_sources, normalize_cjk_markdown
from company_agent.agent.prompts import (
    CRAG_GRADER_SYSTEM_PROMPT,
    PLANNER_SYSTEM_PROMPT,
    SYNTHESIZER_SYSTEM_PROMPT,
)
from company_agent.agent.state import AgentResponse, AgentState, CRAGGrade, ExecutionPlan
from company_agent.config import Settings, get_settings
from company_agent.ingestion.security_guard import wrap_untrusted_chunk_xml
from company_agent.models.llm import LLMClient
from company_agent.rag.retriever import HybridRetriever
from company_agent.storage.sqlite_store import StateStore
from company_agent.tools.analytics_tools import EnterpriseAnalyticsTools
from company_agent.tools.entity_resolver import CompanyProfile, EntityResolver
from company_agent.tools.python_sandbox import run_safe_calc
from company_agent.tools.sql_engine import SchemaAwareSQLEngine


def _classify_stock_dimensions(
    stock_code: str,
    profile: CompanyProfile | None,
    short_name_hint: str = "",
) -> dict[str, str]:
    """根据 6 位证券代码前缀与主表最新年报年份，确定性衍生股别、上市板块与在市状态（零 LLM 成本）。"""
    code = str(stock_code or "").strip().zfill(6)
    name = (profile.latest_short_name if profile else "") or short_name_hint

    if code.startswith(("200", "900")):
        share_type = "B股"
        board = "B股"
    else:
        share_type = "A股"
        if code.startswith("60"):
            board = "沪市主板"
        elif code.startswith(("688", "689")):
            board = "科创板"
        elif code.startswith(("000", "001", "002", "003")):
            board = "深市主板"
        elif code.startswith(("300", "301")):
            board = "创业板"
        elif code.startswith(("8", "4", "92")):
            board = "北交所"
        else:
            board = "其他"

    fin_max = profile.fin_year_max if profile else None
    if "退" in name or (fin_max is not None and fin_max < 2024):
        listing_status = "历史退市/转板"
    elif "ST" in name.upper():
        listing_status = "ST警示"
    else:
        listing_status = "正常在市"

    return {
        "股别": share_type,
        "上市板块": board,
        "在市状态": listing_status,
    }


def _safe_parse_json(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:]).strip()
    return json.loads(text)


class CompanyAgentOrchestrator:
    """基于 LangGraph StateGraph 的多源异构企业智能分析 Agentic RAG 主编排器。"""

    def __init__(
        self,
        llm: LLMClient,
        retriever: HybridRetriever,
        *,
        resolver: EntityResolver | None = None,
        analytics: EnterpriseAnalyticsTools | None = None,
        sql_engine: SchemaAwareSQLEngine | None = None,
        state_store: StateStore | None = None,
        settings: Settings | None = None,
        parallel_tools: bool = True,
    ) -> None:
        self.settings = settings or get_settings()
        self.llm = llm
        self.retriever = retriever
        self.resolver = resolver or EntityResolver(self.settings)
        self.analytics = analytics or EnterpriseAnalyticsTools(self.settings)
        self.sql_engine = sql_engine or SchemaAwareSQLEngine(
            retriever=self.retriever,
            llm=self.llm,
            resolver=self.resolver,
            settings=self.settings,
        )
        self.state_store = state_store
        self.parallel_tools = parallel_tools
        self.graph = self._build_graph()

    def _build_graph(self):
        """构建并编译 LangGraph 状态机（含领域边界短路护栏与 CRAG 条件反思回环）。"""
        builder = StateGraph(AgentState)
        builder.add_node("understand_and_plan", self._node_understand_and_plan)
        builder.add_node("guardrail_response", self._node_guardrail_response)
        builder.add_node("execute_tools", self._node_execute_tools)
        builder.add_node("grade_and_verify", self._node_grade_and_verify)
        builder.add_node("rewrite_and_retry", self._node_rewrite_and_retry)
        builder.add_node("synthesize_report", self._node_synthesize_report)

        builder.add_edge(START, "understand_and_plan")
        builder.add_conditional_edges(
            "understand_and_plan",
            self._route_after_plan,
            {
                "guardrail": "guardrail_response",
                "execute": "execute_tools",
            },
        )
        builder.add_edge("guardrail_response", END)
        builder.add_edge("execute_tools", "grade_and_verify")
        builder.add_conditional_edges(
            "grade_and_verify",
            self._route_after_grade,
            {
                "retry": "rewrite_and_retry",
                "synthesize": "synthesize_report",
            },
        )
        builder.add_edge("rewrite_and_retry", "grade_and_verify")
        builder.add_edge("synthesize_report", END)
        self._pre_synth_graph = self._build_pre_synth_graph()
        return builder.compile()

    def _build_pre_synth_graph(self):
        """构建截至 CRAG 反思完成（或领域护栏短路结束）的子图，供 `stream_events()` 切换为真 Token 流式输出。"""
        builder = StateGraph(AgentState)
        builder.add_node("understand_and_plan", self._node_understand_and_plan)
        builder.add_node("guardrail_response", self._node_guardrail_response)
        builder.add_node("execute_tools", self._node_execute_tools)
        builder.add_node("grade_and_verify", self._node_grade_and_verify)
        builder.add_node("rewrite_and_retry", self._node_rewrite_and_retry)

        builder.add_edge(START, "understand_and_plan")
        builder.add_conditional_edges(
            "understand_and_plan",
            self._route_after_plan,
            {
                "guardrail": "guardrail_response",
                "execute": "execute_tools",
            },
        )
        builder.add_edge("guardrail_response", END)
        builder.add_edge("execute_tools", "grade_and_verify")
        builder.add_conditional_edges(
            "grade_and_verify",
            self._route_after_grade,
            {
                "retry": "rewrite_and_retry",
                "synthesize": END,
            },
        )
        builder.add_edge("rewrite_and_retry", "grade_and_verify")
        return builder.compile()

    # ------------------------------------------------------------------
    # Node 1: 实体识别（支持多轮上下文指代继承）与多工具动态规划
    # ------------------------------------------------------------------
    def _node_understand_and_plan(self, state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        question = state["question"]
        chat_history = state.get("chat_history") or []
        companies: list[CompanyProfile] = self.resolver.extract_companies_from_query(question)

        # 多轮指代继承：若当前追问（如“它近5年研发费用率呢？”）未显式出现公司名，则从最近历史消息中继承主体企业
        inherited_from_history = False
        if not companies and chat_history:
            for prev_msg in reversed(chat_history[-6:]):
                prev_found = self.resolver.extract_companies_from_query(prev_msg.get("content", ""))
                if prev_found:
                    companies = prev_found
                    inherited_from_history = True
                    break

        comp_dicts = [c.to_summary_dict() for c in companies]
        comp_ctx = (
            json.dumps(comp_dicts, ensure_ascii=False, indent=2)
            if comp_dicts
            else "未识别出特定单家公司（可能是行业/区域统计或方法论问题）"
        )

        # 拼接最近 4 条精简历史对话，帮助 Planner 消解“它/该公司/同上”等多轮追问指代
        history_ctx = ""
        if chat_history:
            recent_lines = []
            for m in chat_history[-4:]:
                role_cn = "用户" if m.get("role") == "user" else "助手"
                snippet = (m.get("content") or "").replace("\n", " ")[:240]
                recent_lines.append(f"- {role_cn}: {snippet}")
            history_ctx = "近期对话历史（用于消解追问指代）：\n" + "\n".join(recent_lines) + "\n\n"

        resp = self.llm.chat(
            messages=[
                {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"{history_ctx}"
                        f"已解析企业画像（{'从对话历史继承' if inherited_from_history else '当前轮识别'}）：\n"
                        f"{comp_ctx}\n\n"
                        f"当前用户问题：{question}"
                    ),
                },
            ],
            temperature=0.0,
            max_tokens=600,
            json_mode=True,
        )

        try:
            plan = ExecutionPlan(**_safe_parse_json(resp.content))
        except Exception:
            # 极端 JSON 解析失败时的保守多源兜底计划
            has_ar = any(c.has_annual_report_2019 for c in companies)
            plan = ExecutionPlan(
                query_type="deep_decision",
                use_methodology_rag=True,
                methodology_query=question,
                use_annual_report_rag=has_ar,
                annual_report_query=question,
                use_recruitment_tool=bool(companies),
                use_text_to_sql=True,
                sql_question=question,
                reasoning="Planner JSON fallback",
            )

        # 防护护栏 1：若目标企业都不在 20 家 2019 年报清单内且问句指定了特定公司，避免误检他人年报
        if companies and not any(c.has_annual_report_2019 for c in companies):
            plan.use_annual_report_rag = False

        active_tools = [
            name
            for name, enabled in (
                ("methodology_rag", plan.use_methodology_rag),
                ("annual_report_rag", plan.use_annual_report_rag),
                ("recruitment_tool", plan.use_recruitment_tool),
                ("spatial_tool", plan.use_spatial_tool),
                ("text_to_sql", plan.use_text_to_sql),
            )
            if enabled
        ]

        active_doc_ids = state.get("active_doc_ids") or []
        if active_doc_ids:
            active_tools.append("user_uploaded_docs_rag")

        # 防护护栏 2（结构性双锁）：若规划器未激活任何企业分析工具，则禁止泄漏至通用大模型自由问答，强制走领域护栏
        if plan.query_type not in ("out_of_domain", "capability_intro") and not active_tools:
            plan.query_type = "out_of_domain"
            plan.reasoning = (plan.reasoning + "（未命中任何企业分析数据源，自动触发领域边界护栏）").strip()

        # 防护护栏 3：越界请求或系统能力咨询时清空历史继承实体与全部工具开关，防止污染后续状态
        if plan.query_type in ("out_of_domain", "capability_intro"):
            companies = []
            comp_dicts = []
            active_tools = []
            plan.use_methodology_rag = False
            plan.use_annual_report_rag = False
            plan.use_recruitment_tool = False
            plan.use_spatial_tool = False
            plan.use_text_to_sql = False
            plan.needs_calculation = False

        trace = list(state.get("trace", []))
        trace.append(
            {
                "node": "understand_and_plan",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "companies_found": [f"{c.latest_short_name}({c.stock_code})" for c in companies],
                "query_type": plan.query_type,
                "active_tools": active_tools,
                "reasoning": plan.reasoning,
            }
        )
        return {
            "resolved_companies": comp_dicts,
            "plan": plan.model_dump(),
            "trace": trace,
            "total_tokens": state.get("total_tokens", 0) + resp.total_tokens,
        }

    def _route_after_plan(self, state: AgentState) -> str:
        """Node 1 后条件路由：越界问题与能力咨询直接短路至确定性护栏节点，零工具/零额外大模型消耗。"""
        qtype = state.get("plan", {}).get("query_type", "deep_decision")
        if qtype in ("out_of_domain", "capability_intro"):
            return "guardrail"
        return "execute"

    def _node_guardrail_response(self, state: AgentState) -> dict[str, Any]:
        """确定性领域边界护栏与能力引导节点（绝不调用通用大模型自由发挥，彻底杜绝写算法/闲聊越界）。"""
        t0 = time.perf_counter()
        qtype = state.get("plan", {}).get("query_type", "out_of_domain")
        if qtype == "capability_intro":
            answer = (
                "你好！我是 **CompanyAgent**，专注服务于中国 A 股上市公司的**企业智能分析与商业决策辅助系统**。\n\n"
                "我目前直连以下 5 类多源异构数据底座，支持多轮追问与可溯源分析：\n"
                "- **多年财务面板（949 列超宽表）**：1990–2025 年全 A 股 5,979 家公司年报/季报指标，自动 Text-to-SQL 与 Python 安全沙箱精确计算（CAGR、杜邦 ROE、同比等）；\n"
                "- **企业人才招聘大数据（899 万条）**：2014–2026 年研发/AI 人才密度、薪酬竞争力与同行业基准对标；\n"
                "- **空间布局与区域生态**：2000–2025 年注册地与办公地经纬度分离分析、异地人才城市分布与同省产业集群；\n"
                "- **年报定性事实库**：20 家核心 A 股企业 2019 年完整年报混合检索与精排（客户/供应商集中度、MD&A、经营风险）；\n"
                "- **经管商业方法论知识库**：3 篇顶刊实证论文 + 5 份企业诊断框架。\n\n"
                "你可以直接点击下方建议问题，或输入任意 A 股公司代码/简称开始分析（也可切换顶部 **企业全景看板** 毫秒级浏览任意公司画像）。"
            )
        else:
            answer = (
                "抱歉，这个问题超出了我的业务服务边界。\n\n"
                "我是 **CompanyAgent**，专注于**中国 A 股上市公司企业智能分析与商业决策辅助**，"
                "暂不提供通用编程代码编写（如排序算法/刷题）、日常闲聊或与企业经营分析无关的问答服务。\n\n"
                "我可以为你提供以下专业支持（全部数据均来自真实数仓与年报溯源）：\n"
                "- **财务健康与增长诊断**：查营收、净利润、研发费用、ROE、现金流趋势及精确 CAGR/杜邦拆分；\n"
                "- **研发与 AI 人才扩张评估**：分析企业历年研发岗占比、薪酬水平与同行业均值对标；\n"
                "- **空间与区域生态分析**：识别注册地与办公地分离特征、异地研发中心与产业集群；\n"
                "- **年报深度核查与竞品对比**：核查前五大客户/供应商集中度、历史曾用名（如“深发展A”→平安银行）及多公司横向对比。\n\n"
                "欢迎直接输入你想调研的 A 股公司，或点击下方快捷问题开始分析。"
            )

        trace = list(state.get("trace", []))
        trace.append(
            {
                "node": "guardrail_response",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "query_type": qtype,
                "answer_chars": len(answer),
            }
        )
        return {
            "final_answer": answer,
            "trace": trace,
        }

    # ------------------------------------------------------------------
    # Node 2: 按规划调度多源异构工具（支持线程安全并行执行 + 确定性顺序归并）
    # ------------------------------------------------------------------
    def _node_execute_tools(self, state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        question = state["question"]
        plan = ExecutionPlan(**state["plan"])
        companies = state.get("resolved_companies", [])
        citations: list[str] = list(state.get("citations", []))

        methodology_docs: list[dict[str, Any]] = []
        annual_report_docs: list[dict[str, Any]] = []
        user_doc_chunks: list[dict[str, Any]] = []
        user_doc_audits: list[dict[str, Any]] = []
        recruitment_profiles: list[dict[str, Any]] = []
        spatial_profiles: list[dict[str, Any]] = []
        sql_result: dict[str, Any] | None = None
        active_doc_ids = state.get("active_doc_ids") or []

        def _run_methodology() -> tuple[Any, list[str], str, float]:
            ts = time.perf_counter()
            mq = plan.methodology_query or question
            docs = self.retriever.search_methodology(mq, mode="hybrid", top_k=3, use_rerank=True)
            out_docs = [
                {"id": d.doc_id, "score": d.score, "citation": d.citation, "text": d.text[:700]}
                for d in docs
            ]
            out_cits = [d.citation for d in docs]
            return out_docs, out_cits, f"methodology_rag({len(docs)} docs)", round((time.perf_counter() - ts) * 1000.0, 1)

        def _run_annual() -> tuple[Any, list[str], str, float]:
            ts = time.perf_counter()
            aq = plan.annual_report_query or question
            ar_targets = [c["stock_code"] for c in companies if c.get("has_annual_report_2019")]
            out_docs: list[dict[str, Any]] = []
            out_cits: list[str] = []
            if ar_targets:
                per_k = 5 if len(ar_targets) == 1 else 3
                for code in ar_targets[:3]:
                    docs = self.retriever.search_annual_reports(
                        aq,
                        version="cleaned",
                        mode="hybrid",
                        top_k=per_k,
                        recall_k=20,
                        use_rerank=True,
                        stock_code=code,
                    )
                    for d in docs:
                        out_docs.append(
                            {
                                "id": d.doc_id,
                                "stock_code": d.metadata.get("stock_code"),
                                "company_short": d.metadata.get("company_short"),
                                "page_number": d.metadata.get("page_number"),
                                "score": d.score,
                                "citation": d.citation,
                                "text": d.text,
                            }
                        )
                        out_cits.append(d.citation)
            else:
                docs = self.retriever.search_annual_reports(
                    aq, version="cleaned", mode="hybrid", top_k=5, recall_k=20, use_rerank=True
                )
                for d in docs:
                    out_docs.append(
                        {
                            "id": d.doc_id,
                            "stock_code": d.metadata.get("stock_code"),
                            "company_short": d.metadata.get("company_short"),
                            "page_number": d.metadata.get("page_number"),
                            "score": d.score,
                            "citation": d.citation,
                            "text": d.text,
                        }
                    )
                    out_cits.append(d.citation)
            return out_docs, out_cits, f"annual_report_rag({len(out_docs)} chunks)", round((time.perf_counter() - ts) * 1000.0, 1)

        def _run_recruitment() -> tuple[Any, list[str], str, float]:
            ts = time.perf_counter()
            out_profs: list[dict[str, Any]] = []
            out_cits: list[str] = []
            for c in companies[:3]:
                prof = self.analytics.get_recruitment_profile(
                    c["stock_code"], start_year=plan.start_year, end_year=plan.end_year
                )
                out_profs.append(prof)
                out_cits.append(prof["citation"])
            return out_profs, out_cits, f"recruitment_tool({len(out_profs)} companies)", round((time.perf_counter() - ts) * 1000.0, 1)

        def _run_spatial() -> tuple[Any, list[str], str, float]:
            ts = time.perf_counter()
            out_profs: list[dict[str, Any]] = []
            out_cits: list[str] = []
            for c in companies[:3]:
                sp = self.analytics.get_spatial_profile(c["stock_code"])
                out_profs.append(sp)
                if sp.get("citation"):
                    out_cits.append(sp["citation"])
            return out_profs, out_cits, f"spatial_tool({len(out_profs)} companies)", round((time.perf_counter() - ts) * 1000.0, 1)

        def _run_sql() -> tuple[Any, list[str], str, float]:
            ts = time.perf_counter()
            sq = plan.sql_question or question
            comp_objs = [
                p for c in companies if (p := self.resolver.get_by_code(c["stock_code"])) is not None
            ]
            res = self.sql_engine.query(sq, companies=comp_objs, max_retries=2)
            enriched_rows = self._enrich_sql_rows(res.rows[:500]) if res.success else []
            payload = {
                "success": res.success,
                "sql": res.sql,
                "row_count": res.row_count,
                "attempts": res.attempts,
                "rows": enriched_rows,
                "error_history": res.error_history,
                "citation": res.citation,
            }
            out_cits = [res.citation] if res.success else []
            return payload, out_cits, f"text_to_sql(ok={res.success}, rows={res.row_count}, tries={res.attempts})", round((time.perf_counter() - ts) * 1000.0, 1)

        def _run_user_docs() -> tuple[Any, list[str], str, float]:
            ts = time.perf_counter()
            docs = self.retriever.search_user_docs(
                question,
                doc_ids=active_doc_ids,
                mode="hybrid",
                top_k=4,
                recall_k=16,
                use_rerank=True,
            )
            out_chunks: list[dict[str, Any]] = []
            out_cits: list[str] = []
            for d in docs:
                meta = d.metadata or {}
                vstatus = str(meta.get("verification_status", "unverified_new_period"))
                fname = str(meta.get("filename", "uploaded.pdf"))
                did = str(meta.get("doc_id", ""))
                pg = int(meta.get("page_number", 0))
                wrapped_text = wrap_untrusted_chunk_xml(
                    doc_id=did,
                    filename=fname,
                    verification_status=vstatus,
                    page_number=pg,
                    text=d.text[:1000],
                )
                out_chunks.append(
                    {
                        "doc_id": did,
                        "filename": fname,
                        "page_number": pg,
                        "verification_status": vstatus,
                        "injection_flag": bool(meta.get("injection_flag", False)),
                        "score": d.score,
                        "citation": d.citation,
                        "xml_text": wrapped_text,
                    }
                )
                out_cits.append(d.citation)

            audits: list[dict[str, Any]] = []
            if self.state_store is not None:
                for did in active_doc_ids:
                    rec = self.state_store.get_document(did)
                    if rec:
                        audits.append(
                            {
                                "doc_id": did,
                                "filename": rec.get("filename"),
                                "verification_status": rec.get("verification_status"),
                                "injection_flagged_chunks": rec.get("injection_flagged_chunks", 0),
                                "reconciliation": rec.get("reconciliation") or {},
                            }
                        )
            return (out_chunks, audits), out_cits, f"user_uploaded_docs({len(out_chunks)} chunks)", round((time.perf_counter() - ts) * 1000.0, 1)

        scheduled: list[tuple[str, Callable[[], tuple[Any, list[str], str, float]]]] = []
        if plan.use_methodology_rag:
            scheduled.append(("methodology", _run_methodology))
        if plan.use_annual_report_rag:
            scheduled.append(("annual", _run_annual))
        if active_doc_ids:
            scheduled.append(("user_docs", _run_user_docs))
        if plan.use_recruitment_tool and companies:
            scheduled.append(("recruitment", _run_recruitment))
        if plan.use_spatial_tool and companies:
            scheduled.append(("spatial", _run_spatial))
        if plan.use_text_to_sql:
            scheduled.append(("sql", _run_sql))

        results_map: dict[str, tuple[Any, list[str], str, float]] = {}
        used_parallel = self.parallel_tools and len(scheduled) > 1
        if used_parallel:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(scheduled)) as pool:
                future_to_name = {pool.submit(fn): name for name, fn in scheduled}
                for fut in concurrent.futures.as_completed(future_to_name):
                    name = future_to_name[fut]
                    results_map[name] = fut.result()
        else:
            for name, fn in scheduled:
                results_map[name] = fn()

        # 按固定规范顺序归并结果，保证串行与并行输出 100% 确定性一致
        tool_logs: list[str] = []
        per_tool_ms: dict[str, float] = {}
        for name, _ in scheduled:
            payload, out_cits, log_str, elapsed_ms = results_map[name]
            per_tool_ms[name] = elapsed_ms
            tool_logs.append(log_str)
            citations.extend(out_cits)
            if name == "methodology":
                methodology_docs = payload
            elif name == "annual":
                annual_report_docs = payload
            elif name == "user_docs":
                user_doc_chunks, user_doc_audits = payload
            elif name == "recruitment":
                recruitment_profiles = payload
            elif name == "spatial":
                spatial_profiles = payload
            elif name == "sql":
                sql_result = payload

        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace = list(state.get("trace", []))
        trace.append(
            {
                "node": "execute_tools",
                "latency_ms": wall_ms,
                "parallel_tools": used_parallel,
                "per_tool_ms": per_tool_ms,
                "sum_tool_ms": round(sum(per_tool_ms.values()), 1),
                "executed": tool_logs,
            }
        )
        return {
            "methodology_docs": methodology_docs,
            "annual_report_docs": annual_report_docs,
            "user_doc_chunks": user_doc_chunks,
            "user_doc_audits": user_doc_audits,
            "recruitment_profiles": recruitment_profiles,
            "spatial_profiles": spatial_profiles,
            "sql_result": sql_result,
            "citations": list(dict.fromkeys(citations)),
            "trace": trace,
        }

    # ------------------------------------------------------------------
    # Node 3: CRAG 证据充分性反思 + AST Python 安全计算
    # ------------------------------------------------------------------
    def _node_grade_and_verify(self, state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        question = state["question"]
        plan = ExecutionPlan(**state["plan"])
        ar_docs = state.get("annual_report_docs", [])
        sql_res = state.get("sql_result")
        retry_count = state.get("retry_count", 0)

        # 快速通道：简单事实查找且 Top-1 Cross-Encoder 分数极高（>= 0.85）且无需计算时，免一次 LLM 反思开销！
        top_ar_score = max((d.get("score", 0.0) for d in ar_docs), default=0.0)
        if (
            plan.query_type == "simple_lookup"
            and not plan.needs_calculation
            and ar_docs
            and top_ar_score >= 0.85
        ):
            grade = CRAGGrade(
                is_sufficient=True,
                confidence=round(top_ar_score, 4),
                verification_notes="高置信度简单查找快通道放行（Cross-Encoder score >= 0.85）。",
            )
            trace = list(state.get("trace", []))
            trace.append(
                {
                    "node": "grade_and_verify",
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "fast_path": True,
                    "is_sufficient": True,
                    "top_ar_score": round(top_ar_score, 4),
                    "calcs_run": 0,
                }
            )
            return {
                "crag_grade": grade.model_dump(),
                "calc_results": list(state.get("calc_results", [])),
                "trace": trace,
            }

        # 构造精简证据摘要供 CRAG 反思器审阅
        evidence_brief = {
            "plan_needs_annual_report": plan.use_annual_report_rag,
            "plan_needs_calculation": plan.needs_calculation,
            "retry_count_so_far": retry_count,
            "annual_report_top_snippets": [
                {"citation": d["citation"], "score": d["score"], "text": d["text"][:450]}
                for d in ar_docs[:5]
            ],
            "sql_result_summary": (
                {
                    "success": sql_res["success"],
                    "row_count": sql_res["row_count"],
                    "sample_rows": sql_res["rows"][:8],
                }
                if sql_res
                else None
            ),
            "recruitment_years_count": [
                {"short_name": r.get("short_name"), "years": len(r.get("yearly_trend", []))}
                for r in state.get("recruitment_profiles", [])
            ],
        }

        resp = self.llm.chat(
            messages=[
                {"role": "system", "content": CRAG_GRADER_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"用户问题：{question}\n\n"
                        f"当前已采集证据摘要：\n{json.dumps(evidence_brief, ensure_ascii=False, indent=2)}"
                    ),
                },
            ],
            temperature=0.0,
            max_tokens=700,
            json_mode=True,
        )

        try:
            grade = CRAGGrade(**_safe_parse_json(resp.content))
        except Exception:
            grade = CRAGGrade(is_sufficient=True, confidence=0.7, verification_notes="CRAG JSON fallback")

        # 执行 CRAG 规划的全部确定性 Python 沙箱计算（绝不依赖 LLM 心算！）
        calc_results = list(state.get("calc_results", []))
        citations = list(state.get("citations", []))
        for spec in grade.calculations:
            res = run_safe_calc(spec.expression, spec.variables)
            calc_results.append(
                {
                    "label": spec.label,
                    "expression": spec.expression,
                    "variables": spec.variables,
                    "success": res.success,
                    "value": res.value,
                    "formatted": res.formatted,
                    "error": res.error,
                }
            )
            if res.success:
                citations.append(f"Python AST安全计算沙箱({spec.label}={res.formatted})")

        trace = list(state.get("trace", []))
        trace.append(
            {
                "node": "grade_and_verify",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "fast_path": False,
                "is_sufficient": grade.is_sufficient,
                "confidence": grade.confidence,
                "calcs_run": len(grade.calculations),
                "missing_info": grade.missing_info,
            }
        )
        return {
            "crag_grade": grade.model_dump(),
            "calc_results": calc_results,
            "citations": list(dict.fromkeys(citations)),
            "trace": trace,
            "total_tokens": state.get("total_tokens", 0) + resp.total_tokens,
        }

    def _route_after_grade(self, state: AgentState) -> str:
        """LangGraph 条件路由函数：判断是否触发 CRAG 改写重试，严格防止死循环。"""
        grade = state.get("crag_grade", {})
        retry_count = state.get("retry_count", 0)
        max_retries = state.get("max_retries", 1)
        plan = state.get("plan", {})

        needs_retry = (
            not grade.get("is_sufficient", True)
            and retry_count < max_retries
            and bool(plan.get("use_annual_report_rag"))
            and bool(grade.get("rewritten_annual_query"))
        )
        return "retry" if needs_retry else "synthesize"

    # ------------------------------------------------------------------
    # Node 4: CRAG 改写与二次补查节点
    # ------------------------------------------------------------------
    def _node_rewrite_and_retry(self, state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        grade = state.get("crag_grade", {})
        rewritten_q = grade.get("rewritten_annual_query") or state["question"]
        companies = state.get("resolved_companies", [])
        ar_targets = [c["stock_code"] for c in companies if c.get("has_annual_report_2019")]

        existing_docs = list(state.get("annual_report_docs", []))
        seen_ids = {d["id"] for d in existing_docs}
        citations = list(state.get("citations", []))
        added = 0

        # 使用改写后的查询词 + 更高 recall_k(30) 二次召回，补全证据池
        target_codes = ar_targets[:2] if ar_targets else [None]
        for code in target_codes:
            docs = self.retriever.search_annual_reports(
                rewritten_q,
                version="cleaned",
                mode="hybrid",
                top_k=5,
                recall_k=30,
                use_rerank=True,
                stock_code=code,
            )
            for d in docs:
                if d.doc_id in seen_ids:
                    continue
                seen_ids.add(d.doc_id)
                existing_docs.append(
                    {
                        "id": d.doc_id,
                        "stock_code": d.metadata.get("stock_code"),
                        "company_short": d.metadata.get("company_short"),
                        "page_number": d.metadata.get("page_number"),
                        "score": d.score,
                        "citation": d.citation,
                        "text": d.text,
                    }
                )
                citations.append(d.citation)
                added += 1

        # 按精排相关性降序保留 Top-8 高质量证据
        existing_docs.sort(key=lambda x: x.get("score", 0.0), reverse=True)
        existing_docs = existing_docs[:8]

        new_retry = state.get("retry_count", 0) + 1
        trace = list(state.get("trace", []))
        trace.append(
            {
                "node": "rewrite_and_retry",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "retry_count": new_retry,
                "rewritten_query": rewritten_q,
                "new_chunks_added": added,
            }
        )
        return {
            "annual_report_docs": existing_docs,
            "citations": list(dict.fromkeys(citations)),
            "retry_count": new_retry,
            "trace": trace,
        }

    def _enrich_sql_rows(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """为含股票代码的 SQL 结果集内存自动补全股别、上市板块、在市状态与所属行业（<1ms，供 ChatBI 全量交互筛选）。"""
        if not rows:
            return []
        code_keys = ("stock_code", "公司代码", "证券代码", "股票代码")
        name_keys = ("latest_short_name", "股票简称", "公司简称", "stock_name")
        ind_keys = ("industry_name", "所属行业", "行业名称", "行业")

        sample = rows[0]
        code_col = next((k for k in code_keys if k in sample), None)
        if not code_col:
            return rows

        name_col = next((k for k in name_keys if k in sample), None)
        has_ind = any(k in sample for k in ind_keys)

        enriched: list[dict[str, Any]] = []
        for row in rows:
            new_row = dict(row)
            raw_code = str(row.get(code_col) or "").strip()
            if raw_code.isdigit() and len(raw_code) <= 6:
                code = raw_code.zfill(6)
                prof = self.resolver.get_by_code(code)
                dims = _classify_stock_dimensions(
                    code,
                    prof,
                    short_name_hint=str(row.get(name_col) or "") if name_col else "",
                )
                for k, v in dims.items():
                    new_row.setdefault(k, v)
                if not has_ind and prof and prof.industry_name:
                    new_row.setdefault("所属行业", prof.industry_name)
                if not name_col and prof and prof.latest_short_name:
                    new_row.setdefault("公司简称", prof.latest_short_name)
            enriched.append(new_row)
        return enriched

    # ------------------------------------------------------------------
    # Node 5: 跨源一致性核验与 STAR-V 决策报告生成
    # ------------------------------------------------------------------
    def _build_synthesis_messages(self, state: AgentState) -> list[dict[str, str]]:
        """组装最终报告合成 Prompt（同步 invoke 与 Token 级流式共用同一份证据包）。"""
        question = state["question"]
        plan = state.get("plan", {})
        grade = state.get("crag_grade", {})

        numbered_sources = build_numbered_sources(
            state.get("citations", []),
            state.get("resolved_companies", []),
        )

        # 使用纯中文业务键名并省略空维度，彻底避免 LLM 在正文中复读 `recruitment_evidence` 等内部字段名
        evidence_pack: dict[str, Any] = {
            "问题类型": plan.get("query_type", "deep_decision"),
            "已识别企业": state.get("resolved_companies", []),
            "已编号参考来源": numbered_sources,
        }
        if m_docs := state.get("methodology_docs"):
            evidence_pack["商业分析方法论"] = m_docs
        if ar_docs := state.get("annual_report_docs"):
            evidence_pack["年报原文摘录"] = [
                {"来源": d["citation"], "相关性": d["score"], "正文": d["text"][:900]}
                for d in ar_docs[:6]
            ]
        if u_audits := state.get("user_doc_audits"):
            evidence_pack["用户上传文档可信度核验报告"] = u_audits
        if u_chunks := state.get("user_doc_chunks"):
            evidence_pack["用户上传文档摘录(XML安全隔离)"] = [
                {
                    "来源": d["citation"],
                    "可信状态": d["verification_status"],
                    "隔离正文": d["xml_text"],
                }
                for d in u_chunks[:5]
            ]
        if rec_profs := state.get("recruitment_profiles"):
            evidence_pack["企业招聘与人才数据"] = rec_profs
        if sp_profs := state.get("spatial_profiles"):
            evidence_pack["企业空间与区域布局数据"] = sp_profs
        if sql_res := state.get("sql_result"):
            # LLM 上下文仅送前 20 条样例 + 总条数（节省 >80% Token），全量明细直通前端交互工作台
            rows_all = sql_res.get("rows") or []
            evidence_pack["结构化财务与数仓查询结果"] = {
                "success": sql_res.get("success"),
                "row_count": sql_res.get("row_count", len(rows_all)),
                "sample_rows": rows_all[:20],
                "已截断展示": len(rows_all) > 20,
                "前端已挂载全量交互筛选面板": len(rows_all) >= 2,
            }
        if calcs := state.get("calc_results"):
            evidence_pack["确定性财务计算结果"] = calcs
        if notes := grade.get("verification_notes"):
            evidence_pack["跨源核验备注"] = notes

        chat_history = state.get("chat_history") or []
        history_block = ""
        if chat_history:
            lines = []
            for m in chat_history[-4:]:
                role_cn = "用户" if m.get("role") == "user" else "助手"
                lines.append(f"- {role_cn}: {(m.get('content') or '')[:300]}")
            history_block = "近期对话上下文（请保持连贯，不要重复铺陈上轮已答内容）：\n" + "\n".join(lines) + "\n\n"

        return [
            {"role": "system", "content": SYNTHESIZER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"{history_block}"
                    f"用户问题：{question}\n\n"
                    f"参考资料（严格依据以下资料作答；正文只用「已编号参考来源」中的极简角标 `[1]`、`[2]`，严禁输出 `[来源: ...]` 或内部字段名，文末用 `### 参考来源` 列出业务出处）：\n"
                    f"{json.dumps(evidence_pack, ensure_ascii=False, indent=2)}"
                ),
            },
        ]

    @staticmethod
    def _build_followup_suggestions(state: AgentState) -> dict[str, str]:
        """根据当前分析主体与已用工具，生成 3 个上下文相关的快捷追问建议。"""
        companies = state.get("resolved_companies") or []
        plan = state.get("plan") or {}
        if companies:
            name = companies[0].get("short_name", "该公司")
            code = companies[0].get("stock_code", "")
            suggestions: dict[str, str] = {}
            if not plan.get("use_recruitment_tool"):
                suggestions[f"看{name}研发与AI招聘趋势"] = f"分析{name}（{code}）2019至2025年的研发与AI招聘占比及行业薪酬竞争力。"
            if not plan.get("use_spatial_tool"):
                suggestions[f"查{name}区域与总部办公布局"] = f"分析{name}（{code}）的注册地与办公地空间分离特征、异地人才城市分布及同省同行集群。"
            if not plan.get("use_text_to_sql"):
                suggestions[f"查{name}近年财务指标与CAGR"] = f"查询{name}（{code}）2019至2024年营业收入、净利润、研发费用和ROE，并计算5年营收CAGR。"
            suggestions[f"给{name}做杜邦与现金流风险诊断"] = f"结合杜邦分析框架，诊断{name}（{code}）2019至2024年的ROE驱动因子、资产负债率与经营现金流质量。"
            return dict(list(suggestions.items())[:3])
        return {
            "对比中科创达与同花顺": "对比中科创达（300496）与同花顺（300033）2019至2024年的研发招聘占比、月薪与营收增长。",
            "查广东总部办公分离Top5": "找出广东省内注册地与办公地分离距离最远的前5家上市公司，分析其行业特征。",
            "评估乐鑫科技研发转化效率": "结合商业分析方法论、年报、财务和招聘数据，评估乐鑫科技（688018）的研发投入转化效率。",
        }

    def _node_synthesize_report(self, state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        messages = self._build_synthesis_messages(state)
        resp = self.llm.chat(messages, temperature=0.15, max_tokens=3000)

        # 修复中文 CommonMark 加粗边界（如 `呈现**“北京+深圳”**` -> `呈现 **“北京+深圳”**`），避免前端显示原始 `**`
        clean_answer = normalize_cjk_markdown(resp.content)

        trace = list(state.get("trace", []))
        trace.append(
            {
                "node": "synthesize_report",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "answer_chars": len(clean_answer),
                "tokens": resp.total_tokens,
            }
        )
        return {
            "final_answer": clean_answer,
            "trace": trace,
            "total_tokens": state.get("total_tokens", 0) + resp.total_tokens,
        }

    # ------------------------------------------------------------------
    # 对外执行接口：同步 invoke & 节点+Token双流式 stream_events（均支持多轮 history）
    # ------------------------------------------------------------------
    def invoke(
        self,
        question: str,
        *,
        history: list[dict[str, str]] | None = None,
        active_doc_ids: list[str] | None = None,
        max_retries: int = 1,
    ) -> AgentResponse:
        """同步执行完整 LangGraph Agentic RAG 状态机并返回结构化 `AgentResponse`。"""
        t0 = time.perf_counter()
        init_state: AgentState = {
            "question": question,
            "chat_history": list(history or []),
            "active_doc_ids": list(active_doc_ids or []),
            "max_retries": max_retries,
            "retry_count": 0,
            "trace": [],
            "citations": [],
            "calc_results": [],
            "total_tokens": 0,
        }
        final_state: AgentState = self.graph.invoke(init_state)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        sql_res = final_state.get("sql_result") or {}
        return AgentResponse(
            question=question,
            answer=final_state.get("final_answer", ""),
            query_type=final_state.get("plan", {}).get("query_type", "deep_decision"),
            resolved_companies=final_state.get("resolved_companies", []),
            plan=final_state.get("plan", {}),
            citations=final_state.get("citations", []),
            sql_executed=sql_res.get("sql") if sql_res.get("success") else None,
            calc_results=final_state.get("calc_results", []),
            retry_count=final_state.get("retry_count", 0),
            trace=final_state.get("trace", []),
            total_tokens=final_state.get("total_tokens", 0),
            latency_ms=latency_ms,
        )

    def stream_events(
        self,
        question: str,
        *,
        history: list[dict[str, str]] | None = None,
        active_doc_ids: list[str] | None = None,
        max_retries: int = 1,
    ) -> Iterator[dict[str, Any]]:
        """先按 LangGraph 节点实时推送工具与反思进度，再对最终报告执行真 Token 级打字机流式输出。"""
        t_all = time.perf_counter()
        state: AgentState = {
            "question": question,
            "chat_history": list(history or []),
            "active_doc_ids": list(active_doc_ids or []),
            "max_retries": max_retries,
            "retry_count": 0,
            "trace": [],
            "citations": [],
            "calc_results": [],
            "total_tokens": 0,
        }

        # 阶段 1：流式执行前置 LangGraph 节点（规划 → 领域护栏短路 OR 工具 → CRAG 反思/计算 → 可选改写重试）
        for event in self._pre_synth_graph.stream(state, stream_mode="updates"):
            for node_name, update in event.items():
                if not isinstance(update, dict):
                    continue
                state.update(update)  # type: ignore[arg-type]
                trace_item = (update.get("trace") or [{}])[-1]
                sql_res = update.get("sql_result")

                # 若命中领域护栏/能力引导短路节点：直接输出确定性答复并结束，绝不调用 Synthesizer LLM！
                if node_name == "guardrail_response":
                    guardrail_answer = normalize_cjk_markdown(update.get("final_answer", ""))
                    yield {"event": "token", "delta": guardrail_answer}
                    total_ms = round((time.perf_counter() - t_all) * 1000.0, 2)
                    yield {
                        "event": "node_complete",
                        "node": "guardrail_response",
                        "trace": trace_item,
                        "final_answer": guardrail_answer,
                        "citations": [],
                        "sql_executed": None,
                        "sql_rows": [],
                        "calc_results": [],
                        "resolved_companies": [],
                        "query_type": state.get("plan", {}).get("query_type", "out_of_domain"),
                        "followups": self._build_followup_suggestions(state),
                        "total_latency_ms": total_ms,
                        "all_trace": list(state.get("trace", [])),
                    }
                    return

                yield {
                    "event": "node_complete",
                    "node": node_name,
                    "trace": trace_item,
                    "resolved_companies": update.get("resolved_companies"),
                    "plan": update.get("plan"),
                    "sql_executed": sql_res.get("sql") if isinstance(sql_res, dict) and sql_res.get("success") else None,
                    "sql_rows": sql_res.get("rows") if isinstance(sql_res, dict) and sql_res.get("success") else None,
                    "calc_results": update.get("calc_results"),
                    "citations": update.get("citations"),
                }

        # 阶段 2：最终报告真 Token 级打字机流式生成（支持 Mock LLM 无 stream_chat 时自动降级）
        t_syn = time.perf_counter()
        synth_messages = self._build_synthesis_messages(state)
        chunks: list[str] = []
        if hasattr(self.llm, "stream_chat"):
            for delta in self.llm.stream_chat(synth_messages, temperature=0.15, max_tokens=3000):
                chunks.append(delta)
                yield {"event": "token", "delta": delta}
            raw_answer = "".join(chunks)
        else:
            resp = self.llm.chat(synth_messages, temperature=0.15, max_tokens=3000)
            raw_answer = resp.content
            yield {"event": "token", "delta": raw_answer}

        clean_answer = normalize_cjk_markdown(raw_answer)
        syn_ms = round((time.perf_counter() - t_syn) * 1000.0, 2)
        total_ms = round((time.perf_counter() - t_all) * 1000.0, 2)

        syn_trace = {
            "node": "synthesize_report",
            "latency_ms": syn_ms,
            "answer_chars": len(clean_answer),
        }
        all_trace = list(state.get("trace", [])) + [syn_trace]
        sql_res = state.get("sql_result") or {}
        yield {
            "event": "node_complete",
            "node": "synthesize_report",
            "trace": syn_trace,
            "final_answer": clean_answer,
            "citations": state.get("citations", []),
            "sql_executed": sql_res.get("sql") if sql_res.get("success") else None,
            "sql_rows": sql_res.get("rows") if sql_res.get("success") else None,
            "calc_results": state.get("calc_results", []),
            "resolved_companies": state.get("resolved_companies", []),
            "query_type": state.get("plan", {}).get("query_type", "deep_decision"),
            "followups": self._build_followup_suggestions(state),
            "total_latency_ms": total_ms,
            "all_trace": all_trace,
        }
