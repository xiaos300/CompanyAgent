"""Phase 1 数据底座单元测试与跨源完整性验收套件（L2 业务级注释）。

覆盖范围：
    1. 配置加载与路径解析校验；
    2. Haversine 球面距离算法单元测试；
    3. DuckDB 9 张视图存在性与数据规模校验；
    4. 数据质量红线校验：6 位股票代码前补零、招聘正文水印清零、有效月薪口径约束；
    5. 20 家年报企业跨 4 大数据源 100% 对齐校验；
    6. 广告文件清除与版权/来源保留校验；
    7. 方法论知识库 manifest 完整性校验。
"""

from __future__ import annotations

import json

import duckdb
import pytest

from company_agent.config import get_settings
from company_agent.etl.addresses import _haversine_km


@pytest.fixture(scope="module")
def settings():
    return get_settings()


@pytest.fixture(scope="module")
def db_conn(settings):
    conn = duckdb.connect(str(settings.paths.warehouse_path), read_only=True)
    conn.execute(f"SET memory_limit='{settings.duckdb.memory_limit}';")
    conn.execute(f"SET threads={settings.duckdb.threads};")
    yield conn
    conn.close()


def test_config_loads_and_resolves_paths(settings):
    assert settings.paths.warehouse_path.is_absolute()
    assert settings.paths.warehouse_path.exists()
    assert settings.llm.default_provider == "deepseek"
    assert settings.embedding.active_backend in ("local", "api")
    assert settings.reranker.active_backend in ("local", "api", "disabled")


def test_haversine_distance_accuracy():
    # 同一点距离应为 0
    assert _haversine_km(116.4074, 39.9042, 116.4074, 39.9042) == 0.0
    # 北京到上海直线球面距离约 1,068 km
    dist_bj_sh = _haversine_km(116.4074, 39.9042, 121.4737, 31.2304)
    assert dist_bj_sh is not None
    assert 1050.0 < dist_bj_sh < 1090.0
    # 非法经纬度应返回 None 而不是报错
    assert _haversine_km(999.0, 39.9, 121.4, 31.2) is None


def test_duckdb_all_nine_views_populated(db_conn):
    expected_min_rows = {
        "company_master": 5900,
        "company_aliases": 15000,
        "financials_annual": 95000,
        "financials_quarterly": 400000,
        "financial_metrics_dict": 900,
        "company_addresses": 74000,
        "recruitment_postings": 8_900_000,
        "recruitment_company_year": 100000,
        "recruitment_industry_year": 900,
    }
    for view, min_rows in expected_min_rows.items():
        cnt = db_conn.execute(f"SELECT COUNT(*) FROM {view}").fetchone()[0]
        assert cnt >= min_rows, f"View {view} has {cnt} rows, expected >= {min_rows}"


def test_stock_code_zero_padding_preserved(db_conn):
    # 验证 0 开头股票代码在主表、财务表、地址表与招聘表中均严格保留前导零
    for table in ("company_master", "financials_annual", "company_addresses", "recruitment_company_year"):
        bad = db_conn.execute(
            f"SELECT COUNT(*) FROM {table} WHERE LENGTH(stock_code) <> 6"
        ).fetchone()[0]
        assert bad == 0, f"Found {bad} non-6-char stock_code rows in {table}"

    # 抽检平安银行(000001) 与 深圳能源(000027)
    found = db_conn.execute(
        "SELECT COUNT(DISTINCT stock_code) FROM recruitment_company_year WHERE stock_code IN ('000001', '000027')"
    ).fetchone()[0]
    assert found == 2


def test_recruitment_watermarks_completely_stripped(db_conn):
    # 在标记为含原始水印的记录中，清洗后的 job_description 不得再包含“马克数据网”字样
    residual = db_conn.execute(
        """
        SELECT COUNT(*)
        FROM recruitment_postings
        WHERE had_watermark = true
          AND REGEXP_MATCHES(COALESCE(job_description, ''), '马\\s*克\\s*数\\s*据\\s*网')
        """
    ).fetchone()[0]
    assert residual == 0, f"Found {residual} residual watermark records after cleaning!"


def test_recruitment_salary_sanity_bounds(db_conn):
    invalid = db_conn.execute(
        """
        SELECT COUNT(*)
        FROM recruitment_postings
        WHERE is_valid_monthly_salary = true
          AND (monthly_salary_mid < 1000 OR monthly_salary_mid > 150000 OR monthly_salary_mid IS NULL)
        """
    ).fetchone()[0]
    assert invalid == 0


def test_twenty_annual_report_companies_full_cross_source_alignment(db_conn):
    # 核心 20 家年报企业必须在财务、地址、招聘三张表实现 20/20 对齐
    row = db_conn.execute(
        """
        WITH ar20 AS (
            SELECT stock_code FROM company_master WHERE has_annual_report_2019 = true
        )
        SELECT
            (SELECT COUNT(*) FROM ar20) AS ar_cnt,
            (SELECT COUNT(DISTINCT stock_code) FROM financials_annual WHERE stock_code IN (SELECT stock_code FROM ar20)) AS fin_cnt,
            (SELECT COUNT(DISTINCT stock_code) FROM company_addresses WHERE stock_code IN (SELECT stock_code FROM ar20)) AS addr_cnt,
            (SELECT COUNT(DISTINCT stock_code) FROM recruitment_company_year WHERE stock_code IN (SELECT stock_code FROM ar20)) AS rec_cnt
        """
    ).fetchone()
    assert row == (20, 20, 20, 20), f"Expected (20, 20, 20, 20), got {row}"


def test_ads_removed_and_copyright_preserved(settings):
    ref_dir = settings.paths.recruitment_dir / "参考文献"
    assert not (ref_dir / "00.新人首单免费打印可顺丰包邮 VX扫码.jpg").exists()
    assert not (ref_dir / "马克数据汇总（2026年2月28日更新）.pdf").exists()
    # 版权与数据来源文件必须保留
    assert (settings.paths.financials_dir / "数据来源：国泰安.txt").exists()
    copyright_pdfs = list((settings.paths.financials_dir / "原始数据").rglob("版权声明.pdf"))
    assert len(copyright_pdfs) >= 16


def test_methodology_kb_manifest_integrity(settings):
    meth_dir = settings.paths.methodology_dir
    manifest = meth_dir / "manifest.jsonl"
    assert manifest.exists()
    docs = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(docs) == 8
    for doc in docs:
        assert (meth_dir / doc["source_path"]).exists()
        assert doc["total_chars"] > 500
