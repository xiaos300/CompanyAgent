"""多源企业主数据（Company Master）与别名解析表构建模块（L2 业务级注释）。

核心职责：
    1. 以标准化 6 位 `stock_code` 为全局主键，关联 20 份年报清单、财务年度面板与地址面板；
    2. 汇总每家公司（共 5,979 家）的最新简称、行业分类、最新省市与经纬度、财务覆盖年份及 2019 年报标识；
    3. 抽取全量历史曾用名（如“深发展A”→“平安银行”）、公司全称、股票简称与代码，生成 `company_aliases`（16,128 条映射），
       为后续 Agent 的实体识别（Entity Linking）与自然语言公司名归一化提供查表支撑。
"""

from __future__ import annotations

import json
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
from rich.console import Console

from company_agent.config import Settings

console = Console()


def build_company_master(settings: Settings) -> dict[str, Any]:
    """Build unified company_master and company_alias tables linking all data sources."""
    processed = settings.paths.processed_dir
    annual_pq = processed / "financials" / "financials_annual.parquet"
    addr_pq = processed / "addresses" / "company_addresses.parquet"
    manifest_path = settings.paths.annual_reports_dir / "manifest.jsonl"

    # Load 20 annual report metadata
    ar_by_code: dict[str, dict[str, Any]] = {}
    if manifest_path.exists():
        with open(manifest_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                ar_by_code[rec["stock_code"]] = rec

    spill_dir = settings.duckdb.resolve_temp_dir()
    spill_dir.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(":memory:")
    conn.execute(f"SET memory_limit='{settings.duckdb.memory_limit}';")
    conn.execute(f"SET threads={settings.duckdb.threads};")
    conn.execute(f"SET temp_directory='{spill_dir.as_posix()}';")

    try:
        # Aggregate financial metadata per stock_code
        fin_rows = conn.execute(
            f"""
            WITH ranked AS (
                SELECT
                    stock_code,
                    "股票简称" AS short_name,
                    COALESCE("行业代码1", "行业代码") AS industry_code,
                    COALESCE("行业名称1", "行业名称") AS industry_name,
                    report_year,
                    ROW_NUMBER() OVER (PARTITION BY stock_code ORDER BY report_year DESC) AS rn
                FROM read_parquet('{annual_pq.as_posix()}')
            ),
            agg AS (
                SELECT
                    stock_code,
                    MIN(report_year) AS fin_year_min,
                    MAX(report_year) AS fin_year_max,
                    COUNT(DISTINCT report_year) AS fin_year_count,
                    LIST(DISTINCT "股票简称") FILTER (WHERE "股票简称" IS NOT NULL) AS hist_names
                FROM read_parquet('{annual_pq.as_posix()}')
                GROUP BY stock_code
            )
            SELECT
                a.stock_code,
                r.short_name AS latest_short_name,
                r.industry_code,
                r.industry_name,
                a.fin_year_min,
                a.fin_year_max,
                a.fin_year_count,
                a.hist_names
            FROM agg a
            LEFT JOIN ranked r ON a.stock_code = r.stock_code AND r.rn = 1
            """
        ).fetchall()

        # Aggregate latest address info per stock_code
        addr_rows = conn.execute(
            f"""
            WITH ranked AS (
                SELECT
                    stock_code,
                    stock_name,
                    province,
                    city,
                    reg_address,
                    office_address,
                    office_lon,
                    office_lat,
                    reg_office_distance_km,
                    is_reg_office_separated,
                    stat_year,
                    ROW_NUMBER() OVER (PARTITION BY stock_code ORDER BY stat_date DESC) AS rn
                FROM read_parquet('{addr_pq.as_posix()}')
            )
            SELECT
                stock_code, stock_name, province, city, reg_address, office_address,
                office_lon, office_lat, reg_office_distance_km, is_reg_office_separated, stat_year
            FROM ranked WHERE rn = 1
            """
        ).fetchall()
    finally:
        conn.close()

    addr_map = {r[0]: r for r in addr_rows}
    fin_map = {r[0]: r for r in fin_rows}
    all_codes = sorted(set(fin_map.keys()) | set(addr_map.keys()) | set(ar_by_code.keys()))

    master_records: list[dict[str, Any]] = []
    alias_records: list[dict[str, Any]] = []

    for code in all_codes:
        fin = fin_map.get(code)
        addr = addr_map.get(code)
        ar = ar_by_code.get(code)

        aliases: set[str] = {code}
        if fin and fin[7]:
            for n in fin[7]:
                if n:
                    aliases.add(n.strip())
        if addr and addr[1]:
            aliases.add(addr[1].strip())
        if ar:
            if ar.get("company"):
                aliases.add(ar["company"].strip())
            if ar.get("company_short"):
                aliases.add(ar["company_short"].strip())

        latest_short = (
            (fin[1] if fin and fin[1] else None)
            or (addr[1] if addr and addr[1] else None)
            or (ar.get("company_short") if ar else None)
        )
        full_name = ar.get("company") if ar else None

        master_records.append(
            {
                "stock_code": code,
                "latest_short_name": latest_short,
                "full_name": full_name,
                "aliases_json": json.dumps(sorted(aliases), ensure_ascii=False),
                "industry_code": fin[2] if fin else None,
                "industry_name": fin[3] if fin else None,
                "fin_year_min": int(fin[4]) if fin and fin[4] is not None else None,
                "fin_year_max": int(fin[5]) if fin and fin[5] is not None else None,
                "fin_year_count": int(fin[6]) if fin and fin[6] is not None else 0,
                "province": addr[2] if addr else None,
                "city": addr[3] if addr else None,
                "reg_address": addr[4] if addr else None,
                "office_address": addr[5] if addr else None,
                "office_lon": float(addr[6]) if addr and addr[6] is not None else None,
                "office_lat": float(addr[7]) if addr and addr[7] is not None else None,
                "reg_office_distance_km": float(addr[8]) if addr and addr[8] is not None else None,
                "is_reg_office_separated": bool(addr[9]) if addr and addr[9] is not None else None,
                "addr_latest_year": int(addr[10]) if addr and addr[10] is not None else None,
                "has_annual_report_2019": ar is not None,
                "annual_report_doc_id": ar.get("doc_id") if ar else None,
            }
        )

        for alias in sorted(aliases):
            alias_records.append(
                {
                    "alias": alias,
                    "alias_normalized": alias.replace(" ", "").upper(),
                    "stock_code": code,
                    "latest_short_name": latest_short,
                }
            )

    out_dir = processed / "master"
    out_dir.mkdir(parents=True, exist_ok=True)
    master_pq = out_dir / "company_master.parquet"
    alias_pq = out_dir / "company_aliases.parquet"

    pq.write_table(pa.Table.from_pylist(master_records), master_pq, compression="zstd")
    pq.write_table(pa.Table.from_pylist(alias_records), alias_pq, compression="zstd")

    console.print(
        f"[green]✓ Built company_master:[/green] {len(master_records):,} unique companies, "
        f"{len(alias_records):,} aliases -> {master_pq.name}"
    )
    return {
        "company_master_parquet": str(master_pq),
        "company_aliases_parquet": str(alias_pq),
        "unique_companies": len(master_records),
        "total_aliases": len(alias_records),
    }
