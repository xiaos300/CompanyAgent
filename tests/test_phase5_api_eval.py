"""Phase 5 FastAPI 接口（含 SSE 流式输出）与评测工具单元测试（L2 业务级注释）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from company_agent.agent.markdown_utils import normalize_cjk_markdown
from company_agent.agent.state import AgentResponse
from company_agent.api import create_app
from company_agent.eval import check_required_groups, has_citation
from company_agent.tools import EntityResolver


class _StubOrchestrator:
    """用于 FastAPI 路由、多轮历史透传与 SSE Token 流协议验证的轻量替身。"""

    def __init__(self) -> None:
        self.last_history: list[dict[str, str]] = []

    def invoke(
        self,
        question: str,
        *,
        history: list[dict[str, str]] | None = None,
        max_retries: int = 1,
    ) -> AgentResponse:
        self.last_history = list(history or [])
        return AgentResponse(
            question=question,
            answer=normalize_cjk_markdown("呈现**“北京+深圳”双核布局**，2019–2024 营收 CAGR 为 24.13%。[来源: DuckDB financials_annual]"),
            query_type="financial_analysis",
            resolved_companies=[{"stock_code": "300496", "short_name": "中科创达"}],
            citations=["DuckDB financials_annual", "Python AST安全计算沙箱(CAGR=24.13)"],
            sql_executed="SELECT report_year, \"营业收入\" FROM financials_annual WHERE stock_code='300496' LIMIT 100",
            calc_results=[{"label": "CAGR", "value": 24.13, "success": True}],
            retry_count=0,
            trace=[{"node": "understand_and_plan", "latency_ms": 10.0}],
            total_tokens=500,
            latency_ms=120.5,
        )

    def stream_events(
        self,
        question: str,
        *,
        history: list[dict[str, str]] | None = None,
        max_retries: int = 1,
    ):
        self.last_history = list(history or [])
        yield {"event": "node_complete", "node": "understand_and_plan", "trace": {"latency_ms": 5.0}}
        yield {"event": "token", "delta": "流式测试"}
        yield {"event": "token", "delta": "结果 [来源: DuckDB]"}
        yield {
            "event": "node_complete",
            "node": "synthesize_report",
            "trace": {"latency_ms": 15.0},
            "final_answer": "流式测试结果 [来源: DuckDB]",
            "citations": ["DuckDB"],
            "followups": {"继续追问": "展开分析"},
        }


def test_cjk_markdown_bold_normalizer():
    # 用户实测原句：汉字紧邻 ** 且内侧为中文引号，必须自动补齐左/右边界空格
    raw = "空间上呈现**“北京+深圳”双核布局**特征，同时具备**（高研发）**优势。"
    fixed = normalize_cjk_markdown(raw)
    assert "呈现 **“北京+深圳”双核布局**特征" in fixed
    assert "具备 **（高研发）** 优势" in fixed

    # 代码块内星号绝不被误改
    code_sample = "```python\nx = 2**3\n```\n正文呈现**“双核”**。"
    fixed_code = normalize_cjk_markdown(code_sample)
    assert "x = 2**3" in fixed_code
    assert "正文呈现 **“双核”**。" in fixed_code

    # 兜底清除内部调试型来源泄漏（如 `[来源: 证据包 recruitment_evidence / spatial_evidence 为空]`）
    leaked = "目前暂无该公司招聘与空间披露记录 [来源: 证据包 recruitment_evidence / spatial_evidence 为空]。"
    assert normalize_cjk_markdown(leaked) == "目前暂无该公司招聘与空间披露记录。"

    # 研报级来源美化：内部 DuckDB 表名与多条沙箱公式自动转为简洁编号业务来源
    from company_agent.agent.markdown_utils import build_numbered_sources

    numbered = build_numbered_sources(
        [
            "DuckDB(recruitment_company_year / recruitment_industry_year / recruitment_postings, stock_code='300496', 2019-2024)",
            "DuckDB SQL (12 rows, attempts=1)",
            "Python AST安全计算沙箱(同花顺2019-2024营收CAGR=19.17%)",
            "Python AST安全计算沙箱(同花顺2024同比=17.47%)",
            "中科创达 2019年年报 PDF第18页",
        ],
        [{"stock_code": "300496", "short_name": "中科创达"}],
    )
    assert numbered == [
        {"ref": "[1]", "label": "A 股上市公司招聘大数据（中科创达 300496，2019-2024）"},
        {"ref": "[2]", "label": "国泰安 A 股多维财务与企业数仓（查询 12 条记录）"},
        {"ref": "[3]", "label": "财务指标确定性计算校验（安全沙箱）"},
        {"ref": "[4]", "label": "中科创达 2019年年报 PDF第18页"},
    ]


def test_eval_scoring_helpers():
    assert check_required_groups("2019年营收17.42亿元，2024年41.87亿元，CAGR=19.17%", [["17.42"], ["41.87"], ["19.1"]])
    assert not check_required_groups("资料不足无法回答", [["17.42"]])
    assert has_citation("前五名客户占比41.47% [来源: 江化微 2019年年报 PDF第18页]")
    assert has_citation("同花顺 2019-2024 年营收 CAGR 达 19.17% [1][2]。")
    assert not has_citation("这是一段没有任何出处的纯文本回答。")


def test_fastapi_health_companies_panorama_query_and_sse_stream(tmp_path):
    from company_agent.storage import StateStore

    stub = _StubOrchestrator()
    app = create_app(
        orchestrator=stub,  # type: ignore[arg-type]
        resolver=EntityResolver(),
        state_store=StateStore(tmp_path / "p5_state.db"),
    )
    with TestClient(app) as client:
        # 1. /health
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        # 2. /api/companies（真实 DuckDB EntityResolver：历史曾用名 深发展A → 000001）
        r_comp = client.get("/api/companies", params={"q": "深发展A"})
        assert r_comp.status_code == 200
        body = r_comp.json()
        assert body["count"] >= 1
        assert body["companies"][0]["stock_code"] == "000001"

        # 3. /api/company/{stock_code}/panorama（真实 DuckDB 企业全景数据）
        r_pan = client.get("/api/company/300496/panorama", params={"start_year": 2019, "end_year": 2024})
        assert r_pan.status_code == 200
        pbody = r_pan.json()
        assert pbody["profile"]["stock_code"] == "300496"
        assert len(pbody["financials"]["rows"]) >= 5
        assert len(pbody["recruitment"]["yearly_trend"]) >= 5
        assert pbody["spatial"]["found"] is True

        # 4. /api/query（含多轮 history 透传 + CJK 加粗修复验证）
        history = [{"role": "user", "content": "分析中科创达"}, {"role": "assistant", "content": "中科创达营收稳增"}]
        r_query = client.post("/api/query", json={"question": "那它的空间布局如何？", "history": history})
        assert r_query.status_code == 200
        qbody = r_query.json()
        assert "呈现 **“北京+深圳”双核布局**" in qbody["answer"]
        assert len(stub.last_history) == 2

        # 5. /api/stream (SSE 节点 + Token 双流式协议)
        r_stream = client.post("/api/stream", json={"question": "流式测试问题", "history": history})
        assert r_stream.status_code == 200
        assert "text/event-stream" in r_stream.headers["content-type"]
        events = [
            json.loads(line[6:])
            for line in r_stream.text.splitlines()
            if line.startswith("data: ")
        ]
        assert events[0]["node"] == "understand_and_plan"
        assert any(e.get("event") == "token" for e in events)
        assert events[-1]["event"] == "done"


def test_streamlit_multipage_app_renders_cleanly():
    """使用 Streamlit 官方 AppTest 无头测试对话页与全景看板页渲染与多轮会话状态。"""
    app_dir = str(Path(__file__).resolve().parents[1] / "app")
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)

    from ui_client import normalize_api_base

    # 0. 验证后端地址规范化（空值回退默认 + 缺少 http:// 自动补全）
    assert normalize_api_base("") == "http://127.0.0.1:8000"
    assert normalize_api_base(None) == "http://127.0.0.1:8000"
    assert normalize_api_base("localhost:8000/") == "http://localhost:8000"
    assert normalize_api_base("http://127.0.0.1:8000/") == "http://127.0.0.1:8000"

    mock_panorama = {
        "profile": {"stock_code": "300496", "short_name": "中科创达", "industry": "软件和信息技术服务业", "region": "北京市-北京市", "has_annual_report_2019": True},
        "financials": {"rows": [{"report_year": 2023, "营业收入": 5.24e9, "净利润": 3.95e8, "研发费用": 9.5e8, "净资产收益率A": 0.0488}, {"report_year": 2024, "营业收入": 5.38e9, "净利润": 4.03e8, "研发费用": 1.03e9, "净资产收益率A": 0.0406}]},
        "recruitment": {"yearly_trend": [{"year": 2023, "total_postings": 400, "rd_postings": 320, "rd_pct": 80.0, "industry_rd_pct": 55.0}, {"year": 2024, "total_postings": 500, "rd_postings": 410, "rd_pct": 82.0, "industry_rd_pct": 58.0}], "top_work_cities": [{"city": "北京", "postings": 200, "rd_postings": 160, "median_salary": 22000}]},
        "spatial": {"found": True, "reg_address": "北京市海淀区", "office_address": "北京市海淀区", "reg_office_distance_km": 1.2, "is_reg_office_separated": False, "regional_cluster": {"same_province_industry_peers": 60, "sample_peers": ["数字认证", "银信科技"]}},
    }

    with (
        patch("ui_client.fetch_health", return_value={"status": "ok", "llm_provider": "deepseek", "milvus_mode": "lite"}),
        patch("ui_client.list_persisted_chats", return_value=[]),
        patch("ui_client.fetch_company_panorama", return_value=mock_panorama),
    ):
        # 1. 验证默认页（智能决策对话页）无异常渲染，包含 chat_input 与欢迎区
        at = AppTest.from_file(Path(app_dir) / "streamlit_app.py", default_timeout=10).run()
        assert not at.exception
        assert len(at.chat_input) == 1

        # 1b. 注入一轮含全量 SQL 数据的历史对话，验证 ChatBI 全量交互清单、点赞反馈与 CCv2 一键复制组件
        open_id = at.session_state["chat_id"]
        sample_hefei_rows = [
            {"stock_code": "002230", "latest_short_name": "科大讯飞", "industry_name": "软件和信息技术服务业", "fin_year_min": 2005, "股别": "A股", "上市板块": "深市主板", "在市状态": "正常在市"},
            {"stock_code": "688169", "latest_short_name": "石头科技", "industry_name": "电气机械和器材制造业", "fin_year_min": 2020, "股别": "A股", "上市板块": "科创板", "在市状态": "正常在市"},
            {"stock_code": "300009", "latest_short_name": "安科生物", "industry_name": "医药制造业", "fin_year_min": 2006, "股别": "A股", "上市板块": "创业板", "在市状态": "正常在市"},
            {"stock_code": "833994", "latest_short_name": "翰博高新", "industry_name": "计算机、通信和其他电子设备制造业", "fin_year_min": 2015, "股别": "A股", "上市板块": "北交所", "在市状态": "历史退市/转板"},
        ]
        at.session_state["chats"][open_id] = [
            {"id": "u1", "role": "user", "content": "合肥有哪些上市公司？"},
            {
                "id": "a1",
                "role": "assistant",
                "content": "按注册地城市口径统计，合肥市共有 **4 家示例公司** [1]。",
                "steps": [],
                "seconds": 1.2,
                "sql_executed": "SELECT stock_code, latest_short_name FROM company_master WHERE city='合肥市' LIMIT 500",
                "sql_rows": sample_hefei_rows,
                "citations": ["DuckDB SQL (4 rows, attempts=1)"],
            },
        ]
        at.run()
        assert not at.exception
        # 展开 ChatBI 全量交互清单，验证多维筛选、ECharts 分布图与 ButtonColumn 表格零异常渲染
        at.toggle(key="bi_a1_open").set_value(True).run()
        assert not at.exception
        assert len(at.echarts_chart) >= 1
        assert len(at.dataframe) >= 1

        # 2. 切换至第 2 页（企业全景看板）验证 KPI、ECharts 图表与明细表无异常渲染
        at.switch_page("app_pages/panorama.py").run()
        assert not at.exception
        assert len(at.metric) == 4
        assert len(at.echarts_chart) == 3
        assert len(at.dataframe) == 1
