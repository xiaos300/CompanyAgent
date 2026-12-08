"""Phase 6 持久化底座、线程安全并发工具执行与反馈闭环单元测试（L2 业务级注释）。

测试覆盖：
    1. `StateStore`（SQLite WAL）：多会话持久化、消息顺序与元数据还原、点赞/踩幂等 UPSERT 与取消、级联删除、可观测性汇总；
    2. Node 2 真并发工具执行：对比 `parallel_tools=False` 与 `parallel_tools=True`，验证输出 100% 确定性一致且墙钟耗时显著加速；
    3. FastAPI Phase 6 新增端点：`/api/chats`、`/api/chats/{id}/messages`、`/api/feedback`、`/api/observability/summary` 与自动 Trace 落盘。
"""

from __future__ import annotations

import json
import time
from fastapi.testclient import TestClient

from company_agent.agent import CompanyAgentOrchestrator
from company_agent.agent.state import AgentResponse
from company_agent.api import create_app
from company_agent.models import LLMResponse
from company_agent.rag.retriever import RetrievedDoc
from company_agent.storage import StateStore
from company_agent.tools import EntityResolver
from company_agent.tools.sql_engine import SQLQueryResult


def test_sqlite_store_conversations_messages_feedback_and_observability(tmp_path):
    store = StateStore(tmp_path / "state.db")

    # 1. 多轮消息与复杂证据元数据写入
    store.upsert_message(chat_id="c1", msg_id="m1", role="user", content="合肥有哪些上市公司？")
    store.upsert_message(
        chat_id="c1",
        msg_id="m2",
        role="assistant",
        content="合肥市共有 **87 家上市公司** [1]。",
        meta={
            "query_type": "financial_analysis",
            "sql_executed": "SELECT * FROM company_master WHERE city='合肥市' LIMIT 500",
            "sql_rows": [{"stock_code": "002230", "latest_short_name": "科大讯飞"}],
            "citations": ["DuckDB SQL (87 rows, attempts=1)"],
            "seconds": 3.4,
        },
    )

    convs = store.list_conversations()
    assert len(convs) == 1
    assert convs[0]["chat_id"] == "c1"
    assert convs[0]["message_count"] == 2
    assert "合肥" in convs[0]["title"]

    # 2. 用户反馈幂等 UPSERT（先赞后改踩）并在加载会话时自动还原 feedback_rating
    store.upsert_feedback(
        msg_id="m2",
        chat_id="c1",
        rating=1,
        question="合肥有哪些上市公司？",
        answer_preview="合肥市共有 87 家上市公司",
        query_type="financial_analysis",
        latency_ms=3400.0,
    )
    store.upsert_feedback(msg_id="m2", chat_id="c1", rating=0)

    msgs = store.get_conversation_messages("c1")
    assert len(msgs) == 2
    assert msgs[1]["sql_rows"][0]["stock_code"] == "002230"
    assert msgs[1]["feedback_rating"] == 0

    # 3. 查询链路 Trace 与可观测性聚合
    store.record_query_trace(
        chat_id="c1",
        question="合肥有哪些上市公司？",
        query_type="financial_analysis",
        latency_ms=3400.0,
        tool_latency_ms=1100.0,
        parallel_tools=True,
        total_tokens=1200,
        retry_count=0,
        active_tools=["text_to_sql"],
    )
    store.record_query_trace(
        chat_id="c1",
        question="帮我写冒泡排序",
        query_type="out_of_domain",
        latency_ms=900.0,
        parallel_tools=True,
    )
    obs = store.get_observability_summary()
    assert obs["conversations_count"] == 1
    assert obs["total_queries"] == 2
    assert obs["ood_blocked_count"] == 1
    assert obs["feedback"]["thumbs_down"] == 1
    assert obs["feedback"]["satisfaction_pct"] == 0.0
    assert len(obs["recent_bad_cases"]) == 1

    # 4. 级联删除会话同步清理消息与反馈
    assert store.delete_conversation("c1") is True
    assert store.list_conversations() == []
    assert store.get_conversation_messages("c1") == []
    assert store.get_observability_summary()["feedback"]["total"] == 0


class _DelayedAllToolsLLM:
    def chat(self, messages, **kwargs) -> LLMResponse:
        sys_p = messages[0]["content"]
        if "总控任务规划器" in sys_p:
            return LLMResponse(
                content=json.dumps(
                    {
                        "query_type": "deep_decision",
                        "use_methodology_rag": True,
                        "methodology_query": "创新转化",
                        "use_annual_report_rag": True,
                        "annual_report_query": "中科创达 研发",
                        "use_recruitment_tool": True,
                        "use_spatial_tool": True,
                        "use_text_to_sql": True,
                        "sql_question": "中科创达财务",
                        "needs_calculation": False,
                        "start_year": 2019,
                        "end_year": 2024,
                        "reasoning": "五源全开压测并发执行",
                    },
                    ensure_ascii=False,
                ),
                provider="mock",
                model="mock",
                total_tokens=100,
            )
        if "证据质量反思" in sys_p:
            return LLMResponse(
                content=json.dumps(
                    {
                        "is_sufficient": True,
                        "confidence": 0.95,
                        "missing_info": "",
                        "rewritten_annual_query": "",
                        "calculations": [],
                        "verification_notes": "ok",
                    }
                ),
                provider="mock",
                model="mock",
                total_tokens=80,
            )
        return LLMResponse(content="综合五源证据完成分析 [1]。", provider="mock", model="mock", total_tokens=120)


class _SlowStubRetriever:
    def __init__(self, delay_s: float = 0.12) -> None:
        self.delay_s = delay_s

    def search_methodology(self, *args, **kwargs):
        time.sleep(self.delay_s)
        return [RetrievedDoc(doc_id="m1", score=0.9, text="方法论", citation="方法论《研发创新》", recall_score=0.9)]

    def search_annual_reports(self, *args, **kwargs):
        time.sleep(self.delay_s)
        return [
            RetrievedDoc(
                doc_id="a1",
                score=0.92,
                text="年报片段",
                citation="中科创达 2019年年报 PDF第10页",
                recall_score=0.9,
                metadata={"stock_code": "300496", "company_short": "中科创达", "page_number": 10},
            )
        ]


class _SlowStubAnalytics:
    def __init__(self, delay_s: float = 0.12) -> None:
        self.delay_s = delay_s

    def get_recruitment_profile(self, code: str, **kwargs):
        time.sleep(self.delay_s)
        return {"stock_code": code, "short_name": "中科创达", "yearly_trend": [], "citation": f"DuckDB(recruitment_company_year, stock_code='{code}', 2019-2024)"}

    def get_spatial_profile(self, code: str):
        time.sleep(self.delay_s)
        return {"stock_code": code, "found": True, "citation": f"DuckDB(company_addresses, stock_code='{code}')"}


class _SlowStubSQL:
    def __init__(self, delay_s: float = 0.12) -> None:
        self.delay_s = delay_s

    def query(self, question: str, **kwargs) -> SQLQueryResult:
        time.sleep(self.delay_s)
        return SQLQueryResult(
            success=True,
            question=question,
            sql="SELECT stock_code FROM company_master LIMIT 1",
            columns=["stock_code"],
            rows=[{"stock_code": "300496"}],
            row_count=1,
            attempts=1,
            citation="DuckDB SQL (1 rows, attempts=1)",
        )


def test_parallel_tools_matches_serial_and_speeds_up():
    resolver = EntityResolver()
    common_kwargs = dict(
        llm=_DelayedAllToolsLLM(),
        retriever=_SlowStubRetriever(0.12),
        resolver=resolver,
        analytics=_SlowStubAnalytics(0.12),
        sql_engine=_SlowStubSQL(0.12),
    )

    orch_serial = CompanyAgentOrchestrator(**common_kwargs, parallel_tools=False)  # type: ignore[arg-type]
    orch_parallel = CompanyAgentOrchestrator(**common_kwargs, parallel_tools=True)  # type: ignore[arg-type]

    res_s = orch_serial.invoke("综合分析中科创达（300496）")
    res_p = orch_parallel.invoke("综合分析中科创达（300496）")

    # 1. 串行与并行产物、引用顺序必须 100% 确定性一致
    assert res_s.citations == res_p.citations
    assert res_s.sql_executed == res_p.sql_executed

    tr_s = next(t for t in res_s.trace if t["node"] == "execute_tools")
    tr_p = next(t for t in res_p.trace if t["node"] == "execute_tools")
    assert tr_s["parallel_tools"] is False
    assert tr_p["parallel_tools"] is True
    assert tr_s["executed"] == tr_p["executed"]

    # 2. 5 个 120ms 工具串行 >= 550ms，并发应 < 300ms（实测加速比 >= 2.0x）
    assert tr_s["latency_ms"] >= 550.0
    assert tr_p["latency_ms"] < tr_s["latency_ms"] * 0.55
    assert tr_p["sum_tool_ms"] > tr_p["latency_ms"] * 2.0


def test_fastapi_phase6_persistence_feedback_and_observability_routes(tmp_path):
    store = StateStore(tmp_path / "api_state.db")

    class _MinimalOrch:
        def invoke(self, question: str, *, history=None, max_retries: int = 1):
            return AgentResponse(
                question=question,
                answer="测试答复 [1]。",
                query_type="financial_analysis",
                resolved_companies=[],
                plan={},
                citations=["DuckDB SQL (1 rows, attempts=1)"],
                sql_executed="SELECT 1",
                calc_results=[],
                retry_count=0,
                trace=[
                    {"node": "understand_and_plan", "active_tools": ["text_to_sql"], "query_type": "financial_analysis"},
                    {"node": "execute_tools", "latency_ms": 120.5, "parallel_tools": True},
                ],
                total_tokens=300,
                latency_ms=450.0,
            )

    app = create_app(
        orchestrator=_MinimalOrch(),  # type: ignore[arg-type]
        resolver=EntityResolver(),
        state_store=store,
    )
    with TestClient(app) as client:
        # 1. 保存并读取持久化会话
        r_save = client.post(
            "/api/chats/chat-abc/messages",
            json={"msg_id": "u-1", "role": "user", "content": "查一下合肥上市公司", "meta": {}},
        )
        assert r_save.status_code == 200
        r_list = client.get("/api/chats")
        assert len(r_list.json()["conversations"]) == 1

        # 2. 提交反馈并验证恢复与监控统计
        r_fb = client.post(
            "/api/feedback",
            json={
                "msg_id": "a-1",
                "chat_id": "chat-abc",
                "rating": 1,
                "question": "查一下合肥上市公司",
                "query_type": "financial_analysis",
                "latency_ms": 450.0,
            },
        )
        assert r_fb.status_code == 200
        assert r_fb.json()["action"] == "saved"

        # 3. 触发一次 /api/query 验证自动记录 Trace
        r_q = client.post("/api/query", json={"question": "中科创达营收", "chat_id": "chat-abc"})
        assert r_q.status_code == 200

        r_obs = client.get("/api/observability/summary")
        assert r_obs.status_code == 200
        obs = r_obs.json()
        assert obs["total_queries"] == 1
        assert obs["avg_parallel_tool_ms"] == 120.5
        assert obs["feedback"]["thumbs_up"] == 1

        # 4. 删除会话
        r_del = client.delete("/api/chats/chat-abc")
        assert r_del.status_code == 200 and r_del.json()["deleted"] is True
        assert client.get("/api/chats").json()["conversations"] == []
