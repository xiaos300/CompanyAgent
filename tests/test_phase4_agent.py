"""Phase 4 LangGraph Agentic RAG 状态机单元测试（离线确定性验收）（L2 业务级注释）。

测试覆盖：
    1. Simple Lookup 快通道：验证 Planner 仅激活 `annual_report_rag`，高置信度命中时跳过多余反思直接生成；
    2. CRAG 条件反思回环 + Python 沙箱计算：验证第 1 轮证据不足自动路由至 `rewrite_and_retry`（`retry_count=1`），
       回流 `grade_and_verify` 执行确定性 AST 财务计算，并严格防死循环；
    3. 节点级事件流 `stream_events()`：验证可供 Phase 5 FastAPI SSE 消费的实时节点轨迹输出。
"""

from __future__ import annotations

import json

import pytest

from company_agent.agent import CompanyAgentOrchestrator
from company_agent.config import get_settings
from company_agent.models import LLMResponse, create_embedder, create_reranker
from company_agent.rag import HybridRetriever, MilvusStore
from company_agent.tools import EntityResolver


class _ScriptedAgentLLM:
    """按节点类型返回可控响应的确定性测试替身，验证 LangGraph 状态流转与条件边路由。"""

    def __init__(self, trigger_crag_retry: bool = False, forced_plan: dict | None = None) -> None:
        self.trigger_crag_retry = trigger_crag_retry
        self.forced_plan = forced_plan
        self.crag_calls = 0
        self.synth_calls = 0

    def chat(self, messages, **kwargs) -> LLMResponse:
        sys_prompt = messages[0]["content"]
        if "总控任务规划器" in sys_prompt:
            if self.forced_plan is not None:
                return LLMResponse(
                    content=json.dumps(self.forced_plan, ensure_ascii=False),
                    provider="mock",
                    model="mock",
                    total_tokens=80,
                )
            if self.trigger_crag_retry:
                plan = {
                    "query_type": "deep_decision",
                    "use_methodology_rag": True,
                    "methodology_query": "研发人员招聘与企业创新转化",
                    "use_annual_report_rag": True,
                    "annual_report_query": "中科创达 业务模式 研发投入",
                    "use_recruitment_tool": True,
                    "use_spatial_tool": True,
                    "use_text_to_sql": False,
                    "sql_question": "",
                    "needs_calculation": True,
                    "start_year": 2019,
                    "end_year": 2024,
                    "reasoning": "深度决策需综合方法论、年报、招聘与空间证据",
                }
            else:
                plan = {
                    "query_type": "simple_lookup",
                    "use_methodology_rag": False,
                    "methodology_query": "",
                    "use_annual_report_rag": True,
                    "annual_report_query": "株洲宏达电子股份有限公司 证券简称 股票简称",
                    "use_recruitment_tool": False,
                    "use_spatial_tool": False,
                    "use_text_to_sql": False,
                    "sql_question": "",
                    "needs_calculation": False,
                    "start_year": 2019,
                    "end_year": 2019,
                    "reasoning": "简单年报事实查找，仅调用年报 RAG",
                }
            return LLMResponse(content=json.dumps(plan, ensure_ascii=False), provider="mock", model="mock", total_tokens=100)

        if "证据质量反思与计算规划器" in sys_prompt:
            self.crag_calls += 1
            if self.trigger_crag_retry and self.crag_calls == 1:
                grade = {
                    "is_sufficient": False,
                    "confidence": 0.4,
                    "missing_info": "缺少2019年研发人员数量与占比详情",
                    "rewritten_annual_query": "中科创达 2019年 研发人员数量 占员工总人数比例 研发投入金额",
                    "calculations": [],
                    "verification_notes": "首轮证据偏概括，需补充研发人员章节",
                }
            else:
                grade = {
                    "is_sufficient": True,
                    "confidence": 0.92,
                    "missing_info": "",
                    "rewritten_annual_query": "",
                    "calculations": [
                        {
                            "label": "2019年研发费用率(%)",
                            "expression": "ratio_pct(rd, rev)",
                            "variables": {"rd": 280714540.25, "rev": 1826858644.65},
                        }
                    ],
                    "verification_notes": "二次补查后证据充分，沙箱已计算精确比率",
                }
            return LLMResponse(content=json.dumps(grade, ensure_ascii=False), provider="mock", model="mock", total_tokens=120)

        # Synthesizer 节点
        self.synth_calls += 1
        return LLMResponse(
            content="结论：根据多源证据与安全沙箱计算，目标企业核心数据已核验完毕。[来源: 宏达电子 2019年年报 PDF第8页]",
            provider="mock",
            model="mock",
            total_tokens=200,
        )


@pytest.fixture(scope="module")
def shared_rag():
    settings = get_settings()
    store = MilvusStore(settings)
    embedder = create_embedder(settings)
    reranker = create_reranker(settings)
    retriever = HybridRetriever(store=store, embedder=embedder, reranker=reranker, settings=settings)
    resolver = EntityResolver(settings)
    yield settings, retriever, resolver
    reranker.unload()
    embedder.unload()
    store.close()


def test_agent_simple_lookup_fast_path(shared_rag):
    settings, retriever, resolver = shared_rag
    orch = CompanyAgentOrchestrator(
        llm=_ScriptedAgentLLM(trigger_crag_retry=False),  # type: ignore[arg-type]
        retriever=retriever,
        resolver=resolver,
        settings=settings,
    )
    res = orch.invoke("请问根据2019年年报，株洲宏达电子股份有限公司的证券简称是什么？")
    assert res.query_type == "simple_lookup"
    assert res.retry_count == 0
    assert any(c["stock_code"] == "300726" for c in res.resolved_companies)
    assert any("宏达电子" in cit for cit in res.citations)
    nodes_visited = [t["node"] for t in res.trace]
    assert nodes_visited == ["understand_and_plan", "execute_tools", "grade_and_verify", "synthesize_report"]
    assert res.trace[2].get("fast_path") is True


def test_agent_crag_retry_loop_and_python_sandbox(shared_rag):
    settings, retriever, resolver = shared_rag
    orch = CompanyAgentOrchestrator(
        llm=_ScriptedAgentLLM(trigger_crag_retry=True),  # type: ignore[arg-type]
        retriever=retriever,
        resolver=resolver,
        settings=settings,
    )
    res = orch.invoke("结合方法论、年报、招聘与空间数据评估中科创达（300496）的研发扩张质量", max_retries=1)
    assert res.query_type == "deep_decision"
    assert res.retry_count == 1
    nodes_visited = [t["node"] for t in res.trace]
    # 严格验证条件回环路径：grade -> rewrite_and_retry -> grade -> synthesize
    assert nodes_visited == [
        "understand_and_plan",
        "execute_tools",
        "grade_and_verify",
        "rewrite_and_retry",
        "grade_and_verify",
        "synthesize_report",
    ]
    assert len(res.calc_results) == 1
    assert res.calc_results[0]["success"] is True
    assert res.calc_results[0]["value"] == 15.37
    # 验证 4 类异构证据引用均已进入 citations
    cit_text = " ".join(res.citations)
    assert "方法论" in cit_text or "商业分析框架" in cit_text
    assert "中科创达" in cit_text
    assert "DuckDB" in cit_text
    assert "Python AST安全计算沙箱" in cit_text


def test_agent_stream_events_yields_node_updates(shared_rag):
    settings, retriever, resolver = shared_rag
    orch = CompanyAgentOrchestrator(
        llm=_ScriptedAgentLLM(trigger_crag_retry=False),  # type: ignore[arg-type]
        retriever=retriever,
        resolver=resolver,
        settings=settings,
    )
    events = list(orch.stream_events("株洲宏达电子股份有限公司证券简称是什么？"))
    node_events = [e for e in events if e.get("event") == "node_complete"]
    token_events = [e for e in events if e.get("event") == "token"]
    nodes = [e["node"] for e in node_events]
    assert nodes[0] == "understand_and_plan"
    assert nodes[-1] == "synthesize_report"
    assert len(token_events) >= 1
    assert node_events[-1]["final_answer"]
    assert isinstance(node_events[-1].get("followups"), dict)


def test_agent_multiturn_history_coreference(shared_rag):
    """验证多轮对话代词继承：第 2 轮仅问“它的年报证券简称是什么？”可从 history 继承宏达电子(300726)。"""
    settings, retriever, resolver = shared_rag
    orch = CompanyAgentOrchestrator(
        llm=_ScriptedAgentLLM(trigger_crag_retry=False),  # type: ignore[arg-type]
        retriever=retriever,
        resolver=resolver,
        settings=settings,
    )
    history = [
        {"role": "user", "content": "帮我分析一下株洲宏达电子股份有限公司（300726）"},
        {"role": "assistant", "content": "宏达电子（300726）主营钽电容器等电子元器件。"},
    ]
    res = orch.invoke("它的2019年年报证券简称是什么？", history=history)
    assert any(c["stock_code"] == "300726" for c in res.resolved_companies)
    assert res.answer


def test_agent_out_of_domain_guardrail_blocks_general_coding(shared_rag):
    """红队验收：通用编程/算法题（如冒泡排序）必须被领域护栏短路拦截，零工具调用、零通用大模型越界输出。"""
    settings, retriever, resolver = shared_rag
    # 场景 1：模拟 Planner 漏判（query_type 误填 simple_lookup 但 5 工具全关），验证结构性双锁依然强制拦截
    leaked_plan = {
        "query_type": "simple_lookup",
        "use_methodology_rag": False,
        "methodology_query": "",
        "use_annual_report_rag": False,
        "annual_report_query": "",
        "use_recruitment_tool": False,
        "use_spatial_tool": False,
        "use_text_to_sql": False,
        "sql_question": "",
        "needs_calculation": False,
        "start_year": 2019,
        "end_year": 2024,
        "reasoning": "非企业分析请求",
    }
    mock_llm = _ScriptedAgentLLM(forced_plan=leaked_plan)
    orch = CompanyAgentOrchestrator(
        llm=mock_llm,  # type: ignore[arg-type]
        retriever=retriever,
        resolver=resolver,
        settings=settings,
    )
    history = [{"role": "user", "content": "分析一下中科创达（300496）"}]
    res = orch.invoke("帮我用python写一个冒泡排序", history=history)
    assert res.query_type == "out_of_domain"
    assert res.resolved_companies == []
    assert [t["node"] for t in res.trace] == ["understand_and_plan", "guardrail_response"]
    assert mock_llm.synth_calls == 0
    assert "超出" in res.answer and "def " not in res.answer

    # 同步验证流式接口同样短路，绝不泄漏到 synthesize_report
    events = list(orch.stream_events("帮我用python写一个冒泡排序", history=history))
    node_events = [e for e in events if e.get("event") == "node_complete"]
    assert [e["node"] for e in node_events] == ["understand_and_plan", "guardrail_response"]
    assert node_events[-1]["query_type"] == "out_of_domain"
    assert mock_llm.synth_calls == 0


def test_agent_capability_intro_short_circuit(shared_rag):
    """验证问候语/功能咨询走 capability_intro 快速通道，不触发重型检索或 SQL 工具。"""
    settings, retriever, resolver = shared_rag
    intro_plan = {
        "query_type": "capability_intro",
        "use_methodology_rag": False,
        "methodology_query": "",
        "use_annual_report_rag": False,
        "annual_report_query": "",
        "use_recruitment_tool": False,
        "use_spatial_tool": False,
        "use_text_to_sql": False,
        "sql_question": "",
        "needs_calculation": False,
        "start_year": 2019,
        "end_year": 2024,
        "reasoning": "用户询问系统能力",
    }
    mock_llm = _ScriptedAgentLLM(forced_plan=intro_plan)
    orch = CompanyAgentOrchestrator(
        llm=mock_llm,  # type: ignore[arg-type]
        retriever=retriever,
        resolver=resolver,
        settings=settings,
    )
    res = orch.invoke("你好，你能做什么？")
    assert res.query_type == "capability_intro"
    assert [t["node"] for t in res.trace] == ["understand_and_plan", "guardrail_response"]
    assert mock_llm.synth_calls == 0
    assert "CompanyAgent" in res.answer
