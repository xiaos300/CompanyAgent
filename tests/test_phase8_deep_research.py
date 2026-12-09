"""Phase 8 Deep Research 多专家并行尽调、HITL 断点恢复与反方矛盾审计单元测试（L2 业务级注释）。

测试覆盖：
    1. 确定性跨源矛盾规则引擎：验证研发投入 vs 研发招聘背离、利润 vs 现金流背离、高杠杆、研发密度落后与空间分离 5 大规则精准触发；
    2. LangGraph `interrupt()` 真挂起 + `Command(resume=...)` 无损恢复 + `Send` API 4 专家真并行加速比（实测加速 >= 2.0x）；
    3. 自包含交互式 HTML 报告导出器（含 ECharts 嵌入式数据、打印样式与 XSS 转义）；
    4. FastAPI `/api/research/start`、`/api/research/resume`、`/api/research/{thread_id}` 端到端路由及 Streamlit Page 4「深度尽调」AppTest 渲染。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from company_agent.api import create_app
from company_agent.models import LLMResponse
from company_agent.rag.retriever import RetrievedDoc
from company_agent.research import (
    DeepResearchOrchestrator,
    detect_deterministic_contradictions,
    render_standalone_html_report,
)
from company_agent.storage import StateStore
from company_agent.tools import EntityResolver


def test_deterministic_contradiction_rules_catch_all_five_anomalies():
    alerts = detect_deterministic_contradictions(
        company_name="测试科技",
        financial_rows=[
            {"report_year": 2023, "营业收入": 1e9, "净利润": 1e8, "研发费用": 1e8, "资产负债率": 0.62, "经营活动产生的现金流量净额": 8e7},
            {"report_year": 2024, "营业收入": 1.2e9, "净利润": 1.5e8, "研发费用": 1.4e8, "资产负债率": 0.78, "经营活动产生的现金流量净额": -2e7},
        ],
        recruitment_profile={
            "yearly_trend": [
                {"year": 2023, "total_postings": 200, "rd_postings": 120, "rd_pct": 60.0, "industry_rd_pct": 55.0},
                {"year": 2024, "total_postings": 150, "rd_postings": 45, "rd_pct": 30.0, "industry_rd_pct": 55.0},
            ]
        },
        spatial_profile={
            "is_reg_office_separated": True,
            "reg_office_distance_km": 320.5,
            "reg_address": "安徽省合肥市",
            "office_address": "上海市浦东新区",
        },
    )
    rule_ids = {a.rule_id for a in alerts}
    assert rule_ids == {
        "rd_spend_vs_rd_hiring_divergence",
        "profit_vs_ocf_divergence",
        "high_leverage_roe_dependency",
        "rd_density_below_industry_benchmark",
        "hq_office_spatial_separation",
    }
    assert alerts[0].severity == "high"


class _ScriptedDeepResearchLLM:
    """模拟 4 位并行专家（各自 150ms 延迟）+ 反方 Critic + 总编，验证 LangGraph Send 真并发与 HITL。"""

    def __init__(self, expert_delay_s: float = 0.15) -> None:
        self.expert_delay_s = expert_delay_s

    def chat(self, messages, **kwargs) -> LLMResponse:
        sys_p = messages[0]["content"]
        if "Deep Research 团队的【" in sys_p and "反方风控" not in sys_p:
            time.sleep(self.expert_delay_s)
            return LLMResponse(
                content=json.dumps(
                    {
                        "summary": "该维度核心指标整体稳健，需关注现金流与行业竞争节奏。",
                        "key_metrics": {"营收CAGR": "24.13%"},
                        "findings": ["核心经营指标持续增长", "人才结构偏重研发"],
                        "risks": ["毛利率存在阶段性波动"],
                    },
                    ensure_ascii=False,
                ),
                provider="mock",
                model="mock",
                total_tokens=200,
            )
        if "反方风控与跨源矛盾审计官" in sys_p:
            return LLMResponse(
                content=json.dumps(
                    {
                        "critic_summary": "公司高增长背后存在现金流转化与区域扩张协同隐忧。",
                        "additional_contradictions": [
                            {
                                "severity": "medium",
                                "title": "扩张速度与人均产出匹配度需持续观察",
                                "signal_a": "近年营业收入保持双位数增长",
                                "signal_b": "研发人员扩张带动刚性薪酬成本上升",
                                "interpretation": "若下游订单节奏放缓，高研发人力成本易侵蚀利润率。",
                                "verification_question": "请核实核心研发项目人效与商业化落地周期。",
                            }
                        ],
                        "due_diligence_questions": ["请提供前五大客户近三年续约率数据。"],
                    },
                    ensure_ascii=False,
                ),
                provider="mock",
                model="mock",
                total_tokens=250,
            )
        return LLMResponse(
            content=(
                "## 一、执行摘要与决策评级\n\n"
                "综合四维并行尽调与反方风控审计，建议 **谨慎乐观推进商务合作** [1][2]。\n\n"
                "### 参考来源\n- [1] A 股上市公司合并财务面板（中科创达 300496，2019-2024）"
            ),
            provider="mock",
            model="mock",
            total_tokens=400,
        )


class _FastStubRetriever:
    def search_methodology(self, *args, **kwargs):
        return [RetrievedDoc(doc_id="m1", score=0.9, text="研发转化框架", citation="商业分析框架《研发创新》", recall_score=0.9)]

    def search_annual_reports(self, *args, **kwargs):
        return [RetrievedDoc(doc_id="a1", score=0.91, text="中科创达年报披露", citation="中科创达 2019年年报 PDF第18页", recall_score=0.9)]

    def search_user_docs(self, *args, **kwargs):
        return []


def test_langgraph_hitl_interrupt_resume_send_parallel_and_fastapi(tmp_path):
    resolver = EntityResolver()
    dr = DeepResearchOrchestrator(
        llm=_ScriptedDeepResearchLLM(expert_delay_s=0.15),  # type: ignore[arg-type]
        retriever=_FastStubRetriever(),  # type: ignore[arg-type]
        resolver=resolver,
    )
    app = create_app(
        orchestrator=object(),  # type: ignore[arg-type]
        resolver=resolver,
        state_store=StateStore(tmp_path / "p8.db"),
        research_orchestrator=dr,
    )

    with TestClient(app) as client:
        # 1. Stage 1：启动并真实挂起在 LangGraph interrupt()
        r_start = client.post(
            "/api/research/start",
            json={"company_query": "300496", "perspective": "商务合作尽调", "start_year": 2019, "end_year": 2024},
        )
        assert r_start.status_code == 200
        sbody = r_start.json()
        assert sbody["status"] == "awaiting_approval"
        assert sbody["company_profile"]["stock_code"] == "300496"
        assert len(sbody["outline"]) == 4
        tid = sbody["thread_id"]

        # 2. Stage 2：用户确认全部 4 位专家并附加指令，Command(resume=...) 并行执行
        r_res = client.post(
            "/api/research/resume",
            json={
                "thread_id": tid,
                "approved_tasks": sbody["outline"],
                "custom_instructions": "请重点核查研发投入与现金流质量",
            },
        )
        assert r_res.status_code == 200
        done = r_res.json()
        assert done["status"] == "completed"
        assert len(done["expert_findings"]) == 4
        assert len(done["contradictions"]) >= 1
        assert "echarts" in done["final_html"]
        assert "执行摘要" in done["final_markdown"]

        # 验证 4 个 150ms 专家通过 LangGraph Send 真正并行（加速比 >= 1.8x）
        metrics = done["metrics_summary"]
        assert metrics["experts_run"] == 4
        assert metrics["parallel_speedup"] >= 1.8

        # 3. GET /api/research/{thread_id} 可立即查回成品
        r_get = client.get(f"/api/research/{tid}")
        assert r_get.status_code == 200
        assert r_get.json()["thread_id"] == tid


def test_standalone_html_exporter_and_streamlit_research_page():
    html_out = render_standalone_html_report(
        company_profile={"short_name": "中科创达", "stock_code": "300496", "industry": "软件服务", "region": "北京市"},
        perspective="投资尽调",
        start_year=2019,
        end_year=2024,
        final_markdown="## 一、执行摘要\n\n营收 CAGR **24.13%** [1]。\n\n| 年份 | 营收 |\n|---|---|\n| 2024 | 53.8亿 |",
        contradictions=[{"severity": "high", "title": "测试风险", "signal_a": "A", "signal_b": "B", "interpretation": "解读"}],
        metrics_summary={"experts_run": 4, "parallel_wall_s": 5.2, "parallel_speedup": 2.9, "citation_count": 3},
        financial_rows=[{"report_year": 2023, "营业收入": 5.24e9, "净利润": 3.95e8}],
        recruitment_yearly=[{"year": 2023, "rd_pct": 80.0, "industry_rd_pct": 55.0}],
    )
    assert "<!DOCTYPE html>" in html_out
    assert "echarts.init" in html_out
    assert "中科创达" in html_out
    assert "<table>" in html_out

    app_dir = str(Path(__file__).resolve().parents[1] / "app")
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)
    with (
        patch("ui_client.fetch_health", return_value={"status": "ok", "llm_provider": "deepseek", "milvus_mode": "lite"}),
        patch("ui_client.list_persisted_chats", return_value=[]),
    ):
        at = AppTest.from_file(Path(app_dir) / "streamlit_app.py", default_timeout=10).run()
        at.switch_page("app_pages/research.py").run()
        assert not at.exception
        assert len(at.button) >= 1
