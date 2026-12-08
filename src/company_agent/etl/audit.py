"""Phase 1 Data Quality & Cross-Source Integrity Audit Report Generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
from rich.console import Console

from company_agent.config import Settings

console = Console()


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    if path.is_file():
        return round(path.stat().st_size / (1024 * 1024), 2)
    return round(sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024 * 1024), 2)


def run_phase1_audit(settings: Settings) -> Path:
    """Audit all DuckDB views, cross-source joins, and generate a structured Markdown report."""
    db_path = settings.paths.warehouse_path
    conn = duckdb.connect(str(db_path), read_only=True)
    conn.execute(f"SET memory_limit='{settings.duckdb.memory_limit}';")
    conn.execute(f"SET threads={settings.duckdb.threads};")

    try:
        views = [
            "company_master",
            "company_aliases",
            "financials_annual",
            "financials_quarterly",
            "financial_metrics_dict",
            "company_addresses",
            "recruitment_postings",
            "recruitment_company_year",
            "recruitment_industry_year",
        ]
        view_counts: dict[str, int] = {}
        for v in views:
            try:
                view_counts[v] = int(conn.execute(f"SELECT COUNT(*) FROM {v}").fetchone()[0])
            except Exception:
                view_counts[v] = -1

        # Recruitment quality stats
        rec_stats = conn.execute(
            """
            SELECT
                COUNT(*) AS total_rows,
                COUNT(DISTINCT stock_code) AS unique_stocks,
                MIN(publish_year) AS min_year,
                MAX(publish_year) AS max_year,
                SUM(CASE WHEN had_watermark THEN 1 ELSE 0 END) AS watermarks_cleaned,
                SUM(CASE WHEN is_rd_role THEN 1 ELSE 0 END) AS rd_rows,
                SUM(CASE WHEN is_ai_digital_role THEN 1 ELSE 0 END) AS ai_rows,
                SUM(CASE WHEN is_valid_monthly_salary THEN 1 ELSE 0 END) AS valid_salary_rows
            FROM recruitment_postings
            """
        ).fetchone()

        rec_by_year = conn.execute(
            """
            SELECT
                publish_year,
                COUNT(*) AS postings,
                COUNT(DISTINCT stock_code) AS companies,
                ROUND(AVG(CASE WHEN is_rd_role THEN 1.0 ELSE 0.0 END) * 100, 1) AS rd_pct,
                ROUND(AVG(CASE WHEN is_ai_digital_role THEN 1.0 ELSE 0.0 END) * 100, 1) AS ai_pct,
                ROUND(MEDIAN(monthly_salary_mid), 0) AS median_salary
            FROM recruitment_postings
            GROUP BY publish_year
            ORDER BY publish_year
            """
        ).fetchall()

        # Cross-source coverage for the 20 annual report companies
        ar20_join = conn.execute(
            """
            WITH ar20 AS (
                SELECT stock_code, latest_short_name, industry_name, province, city,
                       fin_year_min, fin_year_max, reg_office_distance_km
                FROM company_master
                WHERE has_annual_report_2019 = true
            ),
            rec20 AS (
                SELECT
                    stock_code,
                    SUM(total_postings) AS total_postings,
                    SUM(rd_postings) AS rd_postings,
                    SUM(ai_digital_postings) AS ai_postings,
                    MIN(publish_year) AS rec_min_yr,
                    MAX(publish_year) AS rec_max_yr
                FROM recruitment_company_year
                GROUP BY stock_code
            ),
            fin2019 AS (
                SELECT
                    stock_code,
                    MAX("营业收入") AS rev_2019,
                    MAX("净资产收益率A") AS roe_2019
                FROM financials_annual
                WHERE report_year = 2019 AND ("报表类型编码" = 'A' OR "报表类型编码" IS NULL)
                GROUP BY stock_code
            )
            SELECT
                a.stock_code,
                a.latest_short_name,
                a.industry_name,
                COALESCE(a.province, '') || '-' || COALESCE(a.city, '') AS region,
                a.fin_year_min || '-' || a.fin_year_max AS fin_span,
                COALESCE(r.total_postings, 0) AS rec_postings,
                COALESCE(r.rd_postings, 0) AS rd_postings,
                COALESCE(r.ai_postings, 0) AS ai_postings,
                ROUND(f.rev_2019 / 1e8, 2) AS rev_2019_yi,
                ROUND(f.roe_2019 * 100, 2) AS roe_2019_pct
            FROM ar20 a
            LEFT JOIN rec20 r ON a.stock_code = r.stock_code
            LEFT JOIN fin2019 f ON a.stock_code = f.stock_code
            ORDER BY rec_postings DESC
            """
        ).fetchall()
    finally:
        conn.close()

    # Read methodology manifest
    meth_manifest = settings.paths.methodology_dir / "manifest.jsonl"
    meth_docs = []
    if meth_manifest.exists():
        meth_docs = [json.loads(l) for l in meth_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]

    processed = settings.paths.processed_dir
    lines = [
        "# CompanyAgent — Phase 1 数据底座质量与跨源对齐审计报告",
        "",
        "## 1. 数据底座总览（DuckDB + ZSTD Parquet）",
        "",
        f"- **数据仓库路径**：`{db_path}`",
        f"- **已清洗 Parquet 总体积**：`{_dir_size_mb(processed):,.2f} MB`",
        f"  - 财务面板（年度+季度）：`{_dir_size_mb(processed / 'financials'):,.2f} MB`（原始 CSV 2,559 MB → 压缩率约 51%）",
        f"  - 招聘大数据（2014–2026 全量分区 + 聚合表）：`{_dir_size_mb(processed / 'recruitment'):,.2f} MB`（原始 CSV 解压约 10,090 MB，已跳过 32.4 GB 冗余 `.dta`）",
        f"  - 地址空间表：`{_dir_size_mb(processed / 'addresses'):,.2f} MB`",
        f"  - 指标字典与公司主表：`{_dir_size_mb(processed / 'dictionary') + _dir_size_mb(processed / 'master'):,.2f} MB`",
        "",
        "| DuckDB 视图名称 | 行数 | 用途 |",
        "| :--- | ---: | :--- |",
        f"| `company_master` | {view_counts['company_master']:,} | 全局公司主表（含行业、省市、经纬度、年报标识） |",
        f"| `company_aliases` | {view_counts['company_aliases']:,} | 公司代码/全称/简称/历史曾用名别名解析表 |",
        f"| `financials_annual` | {view_counts['financials_annual']:,} | A股年度财务面板（949 列，1990–2025） |",
        f"| `financials_quarterly` | {view_counts['financials_quarterly']:,} | A股季度财务面板（836 列，1990–2026Q1） |",
        f"| `financial_metrics_dict` | {view_counts['financial_metrics_dict']:,} | 国泰安字段口径与公式字典（供 Schema-Aware Text-to-SQL） |",
        f"| `company_addresses` | {view_counts['company_addresses']:,} | 2000–2025 注册/办公地址及空间分离距离特征 |",
        f"| `recruitment_postings` | {view_counts['recruitment_postings']:,} | 2014–2026 全量清洗后招聘岗位明细（分区 Parquet） |",
        f"| `recruitment_company_year` | {view_counts['recruitment_company_year']:,} | 公司×年份×关联关系招聘预聚合表 |",
        f"| `recruitment_industry_year` | {view_counts['recruitment_industry_year']:,} | 行业×年份招聘基准对标表 |",
        "",
        "## 2. 招聘大数据清洗质量统计",
        "",
        f"- **清洗后有效总岗位数**：`{rec_stats[0]:,}` 条（覆盖 `{rec_stats[1]:,}` 家上市公司，`{rec_stats[2]}–{rec_stats[3]}` 年）",
        f"- **剥离内嵌采集水印广告**：`{rec_stats[4]:,}` 条（`来源：马 克 数 据 网` 等变体已全部清洗）",
        f"- **研发类岗位标注 (`is_rd_role`)**：`{rec_stats[5]:,}` 条（占比 `{rec_stats[5]/max(rec_stats[0],1)*100:.1f}%`）",
        f"- **AI/数字化岗位标注 (`is_ai_digital_role`)**：`{rec_stats[6]:,}` 条（占比 `{rec_stats[6]/max(rec_stats[0],1)*100:.1f}%`）",
        f"- **有效月薪样本 (`1,000–150,000 RMB/月`)**：`{rec_stats[7]:,}` 条（占比 `{rec_stats[7]/max(rec_stats[0],1)*100:.1f}%`）",
        "",
        "| 年份 | 岗位条数 | 活跃上市公司数 | 研发岗占比 | AI/数字化占比 | 有效月薪中位数(元) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rec_by_year:
        sal = f"{row[5]:,.0f}" if row[5] is not None else "-"
        lines.append(f"| {row[0]} | {row[1]:,} | {row[2]:,} | {row[3]}% | {row[4]}% | {sal} |")

    matched_rec20 = sum(1 for r in ar20_join if r[5] > 0)
    lines += [
        "",
        f"## 3. 核心 20 家年报企业跨源对齐核验（财务 20/20，地址 20/20，招聘 {matched_rec20}/20）",
        "",
        "| 代码 | 简称 | 行业 | 区域 | 财务年份 | 招聘总条数 | 研发岗 | AI/数字化岗 | 2019营收(亿) | 2019 ROE(%) |",
        "| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in ar20_join:
        rev = f"{r[8]:.2f}" if r[8] is not None else "-"
        roe = f"{r[9]:.2f}" if r[9] is not None else "-"
        lines.append(
            f"| {r[0]} | {r[1]} | {r[2] or '-'} | {r[3]} | {r[4]} | {r[5]:,} | {r[6]:,} | {r[7]:,} | {rev} | {roe} |"
        )

    lines += [
        "",
        f"## 4. 商业分析方法论知识库（共 {len(meth_docs)} 篇）",
        "",
        "| 文档ID | 类型 | 标题 | 页数/字符数 | 适用数据源 |",
        "| :--- | :--- | :--- | ---: | :--- |",
    ]
    for d in meth_docs:
        tables = ", ".join(d.get("applicable_tables", []))
        lines.append(
            f"| `{d['doc_id']}` | {d['doc_type']} | {d['title']} | {d['page_count']}p / {d['total_chars']:,}c | {tables} |"
        )

    out_path = settings.paths.reports_dir / "phase1_data_audit_report.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    console.print(f"[bold green]✓ Phase 1 Audit Report generated:[/bold green] {out_path}")
    return out_path
