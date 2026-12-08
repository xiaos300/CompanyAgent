"""Phase 3 企业工具层单元测试与安全红线验收套件（L2 业务级注释）。

覆盖范围：
    1. EntityResolver：代码/简称/全称/历史曾用名（深发展A→000001）与多公司自由文本抽取；
    2. Python 安全计算沙箱：财务专用函数精度校验 + 恶意代码注入/属性逃逸/DoS 拦截测试；
    3. EnterpriseAnalyticsTools：招聘趋势与同行基准、空间布局与同省集群、合并财务快照真实查询；
    4. SQL 安全护栏：只读白名单校验、多语句注入拦截、自动补全 LIMIT；
    5. Schema-Aware Text-to-SQL：多指标拆解 Schema Linking（验证同时召回 ROE 与流动比率）+ Mock Self-Correction 自纠错闭环验证。
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from company_agent.config import get_settings
from company_agent.models import LLMResponse, create_embedder, create_reranker
from company_agent.rag import HybridRetriever, MilvusStore
from company_agent.tools import (
    EnterpriseAnalyticsTools,
    EntityResolver,
    SchemaAwareSQLEngine,
    run_safe_calc,
    validate_readonly_sql,
)


@pytest.fixture(scope="module")
def settings():
    return get_settings()


@pytest.fixture(scope="module")
def resolver(settings):
    return EntityResolver(settings)


def test_entity_resolver_aliases_and_multi_company(resolver):
    # 1. 历史曾用名归一化：深发展A -> 000001（平安银行）
    res_hist = resolver.resolve("深发展A")
    assert res_hist and res_hist[0].stock_code == "000001"

    # 2. 公司全称匹配
    res_full = resolver.resolve("中科创达软件股份有限公司")
    assert res_full and res_full[0].stock_code == "300496"
    assert res_full[0].has_annual_report_2019 is True

    # 3. 自由文本同时抽取多家公司
    extracted = resolver.extract_companies_from_query(
        "请对比中科创达与同花顺在2019到2024年的研发招聘扩张和ROE变化趋势"
    )
    codes = {c.stock_code for c in extracted}
    assert {"300496", "300033"}.issubset(codes)


def test_python_sandbox_financial_math_and_security():
    # 财务公式确定性验证
    r1 = run_safe_calc("yoy_growth(18.27, 14.65)")
    assert r1.success and r1.value == 24.71

    r2 = run_safe_calc("cagr(100, 146.41, 4)")
    assert r2.success and r2.value == 10.0

    r3 = run_safe_calc("dupont_roe(0.15, 0.8, 1.5)")
    assert r3.success and r3.value == 0.18

    r4 = run_safe_calc("percentile_rank(22.5, [5.0, 10.0, 15.0, 22.5, 30.0])")
    assert r4.success and r4.value == 80.0

    # 安全红线：拦截代码执行、属性链逃逸与超大幂次 DoS
    for malicious in [
        "__import__('os').system('ls')",
        "().__class__.__bases__[0].__subclasses__()",
        "open('/etc/passwd').read()",
        "9 ** 999999",
    ]:
        bad = run_safe_calc(malicious)
        assert not bad.success, f"Security sandbox failed to block: {malicious}"


def test_analytics_tools_real_warehouse_queries(settings):
    tools = EnterpriseAnalyticsTools(settings)

    rec = tools.get_recruitment_profile("300496", start_year=2019, end_year=2024)
    assert rec["short_name"] == "中科创达"
    assert len(rec["yearly_trend"]) >= 5
    assert len(rec["top_work_cities"]) >= 3

    spatial = tools.get_spatial_profile("300496")
    assert spatial["found"] is True
    assert spatial["province"] == "北京市"
    assert spatial["regional_cluster"]["same_province_industry_peers"] > 0

    fin = tools.get_financial_snapshot("300496", start_year=2019, end_year=2023)
    assert len(fin["rows"]) >= 4
    assert fin["rows"][0]["营业收入"] is not None


def test_sql_readonly_guard():
    # 合法查询应通过并自动补齐 LIMIT
    ok_sql = validate_readonly_sql("```sql\nSELECT stock_code, \"营业收入\" FROM financials_annual;\n```")
    assert "LIMIT 500" in ok_sql
    assert not ok_sql.endswith(";")

    # 恶意写操作与多语句注入必须全部拦截
    for bad_sql in [
        "DROP TABLE company_master",
        "DELETE FROM company_master WHERE 1=1",
        "SELECT 1; DROP TABLE company_master",
        "COPY financials_annual TO '/tmp/leak.csv'",
        "PRAGMA memory_limit='10GB'",
    ]:
        with pytest.raises(ValueError):
            validate_readonly_sql(bad_sql)


class _MockSelfCorrectLLM:
    """模拟第一轮写错列名、第二轮依据 DuckDB 报错自纠错成功的 LLM。"""

    def __init__(self) -> None:
        self.sql_calls = 0

    def chat(self, messages, **kwargs) -> LLMResponse:
        # 指标拆解调用使用 json_mode=True，与 SQL 生成轮次分开计数
        if kwargs.get("json_mode"):
            return LLMResponse(
                content='{"metrics": ["营业收入", "净资产收益率"]}',
                provider="mock",
                model="mock",
            )
        self.sql_calls += 1
        if self.sql_calls == 1:
            # 故意写一个不存在的列名触发 DuckDB BinderException
            return LLMResponse(
                content='SELECT stock_code, "不存在的营收列" FROM financials_annual WHERE stock_code=\'300496\'',
                provider="mock",
                model="mock",
            )
        return LLMResponse(
            content=(
                'SELECT stock_code, report_year, "营业收入", "净资产收益率A" '
                "FROM financials_annual "
                "WHERE stock_code='300496' AND report_year=2019 "
                'AND ("报表类型编码"=\'A\' OR "报表类型编码" IS NULL)'
            ),
            provider="mock",
            model="mock",
        )


def test_schema_aware_sql_multi_metric_linking_and_self_correction(settings, resolver):
    store = MilvusStore(settings)
    embedder = create_embedder(settings)
    reranker = create_reranker(settings)
    try:
        retriever = HybridRetriever(store=store, embedder=embedder, reranker=reranker, settings=settings)
        engine = SchemaAwareSQLEngine(
            retriever=retriever,
            llm=_MockSelfCorrectLLM(),  # type: ignore[arg-type]
            resolver=resolver,
            settings=settings,
        )

        # 1. 验证多指标拆解 Schema Linking 能同时召回 ROE 与流动比率（修复 Phase 2 单查漏指标问题）
        linked = engine.link_financial_schema(
            "杜邦分析净资产收益率与偿债能力流动比率",
            use_llm_decompose=False,
        )
        col_names = {m["column_name"] for m in linked}
        assert any("净资产收益率" in c for c in col_names), f"Missing ROE in {col_names}"
        assert "流动比率" in col_names, f"Missing 流动比率 in {col_names}"

        # 2. 验证 Self-Correction 自纠错闭环（第 1 轮报错 → 第 2 轮自动修正并成功返回真实行）
        result = engine.query("查询中科创达2019年的营业收入和净资产收益率", max_retries=2)
        assert result.success is True
        assert result.attempts == 2
        assert len(result.error_history) == 1
        assert result.row_count >= 1
        assert result.rows[0]["stock_code"] == "300496"
    finally:
        reranker.unload()
        embedder.unload()
        store.close()
