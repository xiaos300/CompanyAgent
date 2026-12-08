"""上市公司千万级招聘大数据分年流式 ETL（L2 业务级注释）。

核心职责：
    1. 从 3.75GB 的 RAR5 归档（`分年份保存数据.rar`）中按年份**逐个提取 `.csv`**，直接跳过 32.4GB 冗余 `.dta`；
    2. 使用 DuckDB 流式完成清洗与特征工程：
       - 兼容跨年表头差异（2019/2024/2025 末尾存在无名空列，动态生成 `columns` 映射避免解析错位）；
       - 统一股票代码为 6 位前补零字符串（修复 `1.0`、`27` 等去零问题）；
       - 用正则剥离 `职位描述` 末尾隐藏的 164 万条采集水印广告（如 `来源：马 克 数 据 网`）；
       - 构造有效月薪标记（过滤小时工/异常年薪）、学历标准化、研发岗（`is_rd_role`）与 AI/数字化岗（`is_ai_digital_role`）规则标注；
    3. 写出 Hive 分区 ZSTD Parquet（`year=YYYY/part.parquet`）后**立即删除临时 CSV**，控制磁盘与内存峰值；
    4. 基于全量分区 Parquet 离线预聚合公司×年度与行业×年度统计表，支撑毫秒级（<5ms）热查询。
"""

from __future__ import annotations

import csv
import gc
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import duckdb
from rich.console import Console

from company_agent.config import Settings

console = Console()

RECRUITMENT_YEARS = list(range(2014, 2027))

# Watermark pattern matching "来源：马 克 数 据 网", "（来自 马克数据网）", etc.
WATERMARK_REGEX = r"[（(\[]?\s*(来源\s*[:：]|来自)?\s*马\s*克\s*数\s*据\s*网\s*[)）\]]?"


def _find_7z_binary() -> str:
    """Locate 7zz/7z binary (preferring project .venv/bin/7zz)."""
    venv_7zz = Path(sys.executable).resolve().parent / "7zz"
    if venv_7zz.exists():
        return str(venv_7zz)
    for name in ("7zz", "7z"):
        found = shutil.which(name)
        if found:
            return found
    raise FileNotFoundError(
        "7zz/7z binary not found. Expected .venv/bin/7zz or 7z on PATH to extract RAR5 archives."
    )


def _create_duckdb_conn(settings: Settings) -> duckdb.DuckDBPyConnection:
    spill_dir = settings.duckdb.resolve_temp_dir()
    spill_dir.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(":memory:")
    conn.execute(f"SET memory_limit='{settings.duckdb.memory_limit}';")
    conn.execute(f"SET threads={settings.duckdb.threads};")
    conn.execute(f"SET temp_directory='{spill_dir.as_posix()}';")
    conn.execute("SET preserve_insertion_order=false;")
    return conn


def _detect_csv_columns(csv_path: Path) -> list[str]:
    with open(csv_path, encoding="utf-8-sig", errors="replace") as f:
        header = next(csv.reader(f))
    return header


def _extract_single_year_csv(rar_path: Path, year: int, tmp_dir: Path) -> Path:
    """Extract only one year's .csv file from the non-solid RAR5 archive."""
    seven_z = _find_7z_binary()
    target_name = f"上市公司招聘数据{year}.csv"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out_path = tmp_dir / target_name
    if out_path.exists():
        out_path.unlink()

    cmd = [seven_z, "e", "-y", f"-o{tmp_dir.as_posix()}", rar_path.as_posix(), target_name]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not out_path.exists():
        raise RuntimeError(
            f"Failed to extract {target_name} from {rar_path.name}: {res.stderr or res.stdout}"
        )
    return out_path


def _process_single_year_csv(
    settings: Settings,
    csv_path: Path,
    year: int,
    out_parquet: Path,
) -> dict[str, Any]:
    """Stream one year's CSV via DuckDB -> cleaned, enriched ZSTD Parquet."""
    header = _detect_csv_columns(csv_path)
    # Build explicit column mapping so trailing empty comma column in 2019/2024/2025 never breaks loading
    col_types: dict[str, str] = {}
    for idx, col in enumerate(header):
        name = col.strip()
        if not name:
            name = f"_extra_empty_{idx}"
        elif name in col_types:
            name = f"{name}_{idx}"
        col_types[name] = "VARCHAR"

    cols_sql = ", ".join(f"'{k}': 'VARCHAR'" for k in col_types)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)

    rd_pattern = (
        "(研发|算法|工程师|架构师|开发|程序员|软件|硬件|芯片|半导体|嵌入式|测试|运维|前端|后端|"
        "全栈|系统设计|机械设计|电气设计|工艺|科研|研究员|科学家|博士后|实验室|专利|技术专家)"
    )
    ai_digital_pattern = (
        "(人工智能|大模型|LLM|AIGC|机器学习|深度学习|自然语言|NLP|计算机视觉|CV|算法|"
        "大数据|数据挖掘|数据科学|数据仓库|数据分析|云计算|物联网|IoT|数字化|智能制造|机器人|自动驾驶)"
    )

    sql = f"""
    COPY (
        WITH raw AS (
            SELECT *
            FROM read_csv(
                '{csv_path.as_posix()}',
                header=true,
                columns={{{cols_sql}}},
                delim=',',
                quote='"',
                escape='"',
                strict_mode=false,
                ignore_errors=true,
                max_line_size=10485760,
                parallel=true
            )
        ),
        cleaned AS (
            SELECT
                LPAD(
                    REGEXP_REPLACE(TRIM(COALESCE("关联股票代码", '')), '\\.0$', ''),
                    6, '0'
                ) AS stock_code,
                NULLIF(TRIM("股票简称"), '') AS stock_short_name,
                NULLIF(TRIM("企业名称"), '') AS company_name,
                NULLIF(TRIM("与上市公司关系"), '') AS relation_type,
                NULLIF(TRIM("上市公司行业"), '') AS industry_name,
                COALESCE(
                    TRY_CAST(REGEXP_REPLACE(TRIM(COALESCE("招聘发布年份", '')), '\\.0$', '') AS INTEGER),
                    {year}
                ) AS publish_year,
                TRY_CAST(REGEXP_REPLACE(TRIM(COALESCE("招聘结束年份", '')), '\\.0$', '') AS INTEGER) AS end_year,
                NULLIF(TRIM("招聘发布日期"), '') AS publish_date,
                NULLIF(TRIM("招聘结束日期"), '') AS end_date,
                NULLIF(TRIM("招聘岗位"), '') AS job_title,
                NULLIF(TRIM("工作城市"), '') AS work_city,
                NULLIF(TRIM("工作区域"), '') AS work_district,
                NULLIF(TRIM("公司地点"), '') AS company_location,
                NULLIF(TRIM("工作地点"), '') AS work_location,
                TRY_CAST(NULLIF(TRIM("最低月薪"), '') AS DOUBLE) AS min_salary_raw,
                TRY_CAST(NULLIF(TRIM("最高月薪"), '') AS DOUBLE) AS max_salary_raw,
                NULLIF(TRIM("学历要求"), '') AS edu_raw,
                NULLIF(TRIM("要求经验"), '') AS exp_raw,
                NULLIF(TRIM("招聘人数"), '') AS headcount_raw,
                TRY_CAST(
                    NULLIF(REGEXP_EXTRACT(COALESCE("招聘人数", ''), '(\\d+)', 1), '')
                    AS INTEGER
                ) AS headcount_num,
                NULLIF(TRIM("招聘类别"), '') AS job_type,
                NULLIF(TRIM("初级分类"), '') AS job_category,
                NULLIF(TRIM("来源"), '') AS platform_source,
                TRIM(
                    REGEXP_REPLACE(
                        COALESCE("职位描述", ''),
                        '{WATERMARK_REGEX}',
                        '',
                        'g'
                    )
                ) AS job_description,
                REGEXP_MATCHES(COALESCE("职位描述", ''), '马\\s*克\\s*数\\s*据\\s*网') AS had_watermark
            FROM raw
            WHERE "关联股票代码" IS NOT NULL
              AND TRIM("关联股票代码") <> ''
              AND REGEXP_MATCHES(REGEXP_REPLACE(TRIM("关联股票代码"), '\\.0$', ''), '^\\d{{1,6}}$')
        )
        SELECT
            stock_code,
            stock_short_name,
            company_name,
            relation_type,
            industry_name,
            publish_year,
            end_year,
            publish_date,
            end_date,
            job_title,
            work_city,
            work_district,
            company_location,
            work_location,
            min_salary_raw,
            max_salary_raw,
            CASE
                WHEN min_salary_raw >= 1000 AND max_salary_raw <= 150000 AND max_salary_raw >= min_salary_raw
                THEN true
                ELSE false
            END AS is_valid_monthly_salary,
            CASE
                WHEN min_salary_raw >= 1000 AND max_salary_raw <= 150000 AND max_salary_raw >= min_salary_raw
                THEN (min_salary_raw + max_salary_raw) / 2.0
                ELSE NULL
            END AS monthly_salary_mid,
            edu_raw,
            CASE
                WHEN edu_raw LIKE '%博士%' THEN '博士'
                WHEN edu_raw LIKE '%硕士%' OR edu_raw LIKE '%研究生%' OR edu_raw LIKE '%MBA%' THEN '硕士'
                WHEN edu_raw LIKE '%本科%' OR edu_raw LIKE '%统招%' THEN '本科'
                WHEN edu_raw LIKE '%大专%' OR edu_raw LIKE '%专科%' THEN '大专'
                WHEN edu_raw LIKE '%高中%' OR edu_raw LIKE '%中专%' OR edu_raw LIKE '%技校%' OR edu_raw LIKE '%初中%' THEN '高中及以下'
                ELSE '不限/其他'
            END AS edu_level_norm,
            exp_raw,
            headcount_raw,
            CASE WHEN headcount_num > 0 AND headcount_num < 10000 THEN headcount_num ELSE NULL END AS headcount_num,
            job_type,
            job_category,
            platform_source,
            REGEXP_MATCHES(COALESCE(job_title, '') || ' ' || COALESCE(job_category, ''), '{rd_pattern}') AS is_rd_role,
            REGEXP_MATCHES(
                COALESCE(job_title, '') || ' ' || COALESCE(job_category, '') || ' ' || LEFT(COALESCE(job_description, ''), 400),
                '{ai_digital_pattern}'
            ) AS is_ai_digital_role,
            had_watermark,
            NULLIF(job_description, '') AS job_description
        FROM cleaned
    )
    TO '{out_parquet.as_posix()}'
    (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000);
    """

    conn = _create_duckdb_conn(settings)
    try:
        conn.execute(sql)
        stats = conn.execute(
            f"""
            SELECT
                COUNT(*) AS rows,
                COUNT(DISTINCT stock_code) AS unique_stocks,
                SUM(CASE WHEN had_watermark THEN 1 ELSE 0 END) AS watermarks_cleaned,
                SUM(CASE WHEN is_rd_role THEN 1 ELSE 0 END) AS rd_rows,
                SUM(CASE WHEN is_ai_digital_role THEN 1 ELSE 0 END) AS ai_rows
            FROM read_parquet('{out_parquet.as_posix()}')
            """
        ).fetchone()
    finally:
        conn.close()
        gc.collect()

    size_mb = out_parquet.stat().st_size / (1024 * 1024)
    return {
        "year": year,
        "rows": int(stats[0]),
        "unique_stocks": int(stats[1]),
        "watermarks_cleaned": int(stats[2] or 0),
        "rd_rows": int(stats[3] or 0),
        "ai_rows": int(stats[4] or 0),
        "parquet_mb": round(size_mb, 2),
    }


def build_recruitment_aggregates(settings: Settings) -> dict[str, Any]:
    """Compute compact company-year and industry-year recruitment summary tables out-of-core."""
    rec_root = settings.paths.processed_dir / "recruitment"
    glob_pattern = (rec_root / "year=*" / "part.parquet").as_posix()
    comp_agg_pq = rec_root / "recruitment_company_year.parquet"
    ind_agg_pq = rec_root / "recruitment_industry_year.parquet"

    conn = _create_duckdb_conn(settings)
    try:
        console.print("[cyan]Building recruitment_company_year aggregate table...[/cyan]")
        conn.execute(
            f"""
            COPY (
                SELECT
                    stock_code,
                    publish_year,
                    COALESCE(relation_type, '未知') AS relation_type,
                    ANY_VALUE(stock_short_name) AS stock_short_name,
                    ANY_VALUE(industry_name) AS industry_name,
                    COUNT(*) AS total_postings,
                    SUM(CASE WHEN is_rd_role THEN 1 ELSE 0 END) AS rd_postings,
                    ROUND(SUM(CASE WHEN is_rd_role THEN 1 ELSE 0 END)::DOUBLE / NULLIF(COUNT(*), 0), 4) AS rd_ratio,
                    SUM(CASE WHEN is_ai_digital_role THEN 1 ELSE 0 END) AS ai_digital_postings,
                    ROUND(SUM(CASE WHEN is_ai_digital_role THEN 1 ELSE 0 END)::DOUBLE / NULLIF(COUNT(*), 0), 4) AS ai_digital_ratio,
                    SUM(CASE WHEN edu_level_norm IN ('本科', '硕士', '博士') THEN 1 ELSE 0 END) AS bachelor_plus_postings,
                    SUM(CASE WHEN edu_level_norm IN ('硕士', '博士') THEN 1 ELSE 0 END) AS master_plus_postings,
                    SUM(CASE WHEN edu_level_norm = '博士' THEN 1 ELSE 0 END) AS phd_postings,
                    ROUND(
                        SUM(CASE WHEN edu_level_norm IN ('本科', '硕士', '博士') THEN 1 ELSE 0 END)::DOUBLE
                        / NULLIF(COUNT(*), 0), 4
                    ) AS bachelor_plus_ratio,
                    ROUND(AVG(monthly_salary_mid), 2) AS avg_monthly_salary,
                    ROUND(MEDIAN(monthly_salary_mid), 2) AS median_monthly_salary,
                    COUNT(monthly_salary_mid) AS valid_salary_postings,
                    COUNT(DISTINCT work_city) AS distinct_work_cities,
                    MODE(work_city) AS top_work_city
                FROM read_parquet('{glob_pattern}', hive_partitioning=true)
                GROUP BY stock_code, publish_year, COALESCE(relation_type, '未知')
            )
            TO '{comp_agg_pq.as_posix()}'
            (FORMAT PARQUET, COMPRESSION ZSTD);
            """
        )

        console.print("[cyan]Building recruitment_industry_year aggregate table...[/cyan]")
        conn.execute(
            f"""
            COPY (
                SELECT
                    COALESCE(industry_name, '未知行业') AS industry_name,
                    publish_year,
                    COUNT(*) AS total_postings,
                    COUNT(DISTINCT stock_code) AS active_companies,
                    SUM(CASE WHEN is_rd_role THEN 1 ELSE 0 END) AS rd_postings,
                    ROUND(SUM(CASE WHEN is_rd_role THEN 1 ELSE 0 END)::DOUBLE / NULLIF(COUNT(*), 0), 4) AS rd_ratio,
                    SUM(CASE WHEN is_ai_digital_role THEN 1 ELSE 0 END) AS ai_digital_postings,
                    ROUND(SUM(CASE WHEN is_ai_digital_role THEN 1 ELSE 0 END)::DOUBLE / NULLIF(COUNT(*), 0), 4) AS ai_digital_ratio,
                    ROUND(AVG(monthly_salary_mid), 2) AS avg_monthly_salary,
                    ROUND(MEDIAN(monthly_salary_mid), 2) AS median_monthly_salary
                FROM read_parquet('{glob_pattern}', hive_partitioning=true)
                GROUP BY COALESCE(industry_name, '未知行业'), publish_year
            )
            TO '{ind_agg_pq.as_posix()}'
            (FORMAT PARQUET, COMPRESSION ZSTD);
            """
        )

        comp_rows = conn.execute(f"SELECT COUNT(*) FROM read_parquet('{comp_agg_pq.as_posix()}')").fetchone()[0]
        ind_rows = conn.execute(f"SELECT COUNT(*) FROM read_parquet('{ind_agg_pq.as_posix()}')").fetchone()[0]
    finally:
        conn.close()

    console.print(
        f"[green]✓ Recruitment aggregates built:[/green] "
        f"company-year={comp_rows:,} rows, industry-year={ind_rows:,} rows"
    )
    return {
        "company_year_parquet": str(comp_agg_pq),
        "company_year_rows": int(comp_rows),
        "industry_year_parquet": str(ind_agg_pq),
        "industry_year_rows": int(ind_rows),
    }


def run_recruitment_etl(
    settings: Settings,
    years: list[int] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Extract and process recruitment CSVs year-by-year with zero OOM & immediate temp cleanup."""
    rar_path = settings.paths.recruitment_dir / "分年份保存数据.rar"
    out_root = settings.paths.processed_dir / "recruitment"
    tmp_dir = settings.paths.tmp_dir / "recruitment_extract"
    target_years = years or RECRUITMENT_YEARS

    yearly_stats: list[dict[str, Any]] = []
    for year in target_years:
        out_pq = out_root / f"year={year}" / "part.parquet"
        if out_pq.exists() and not force:
            conn = _create_duckdb_conn(settings)
            cnt = conn.execute(f"SELECT COUNT(*) FROM read_parquet('{out_pq.as_posix()}')").fetchone()[0]
            conn.close()
            console.print(f"[yellow]Skipping existing year={year} ({cnt:,} rows)[/yellow]")
            yearly_stats.append(
                {
                    "year": year,
                    "rows": int(cnt),
                    "parquet_mb": round(out_pq.stat().st_size / (1024 * 1024), 2),
                    "skipped": True,
                }
            )
            continue

        console.print(f"[cyan]Extracting & processing recruitment year={year}...[/cyan]")
        csv_path = _extract_single_year_csv(rar_path, year, tmp_dir)
        try:
            stat = _process_single_year_csv(settings, csv_path, year, out_pq)
            yearly_stats.append(stat)
            console.print(
                f"  [green]✓ year={year}:[/green] {stat['rows']:,} rows, "
                f"{stat['unique_stocks']:,} stocks, "
                f"watermarks_cleaned={stat['watermarks_cleaned']:,}, "
                f"R&D={stat['rd_rows']:,}, AI/Digital={stat['ai_rows']:,} "
                f"-> {stat['parquet_mb']} MB"
            )
        finally:
            # Always clean up temp CSV immediately so disk usage stays minimal
            if csv_path.exists():
                csv_path.unlink()

    if tmp_dir.exists() and not any(tmp_dir.iterdir()):
        tmp_dir.rmdir()

    agg_stats = build_recruitment_aggregates(settings)
    return {"yearly": yearly_stats, "aggregates": agg_stats}
