"""国泰安（CSMAR）上市公司财务面板与指标字典流式 ETL（L2 业务级注释）。

核心职责：
    1. 将超大超宽 CSV（年度 949 列 / 608MB、季度 836 列 / 1.95GB）以流式方式转为 ZSTD 压缩 Parquet；
    2. 扫描原始数据目录内 18 份 `[DES][xlsx].txt` 与顶层 `字段说明.txt`，汇总构建 950 列财务指标字典
       （包含官方 CSMAR 编码、财务分类、公式口径与年度非空率），作为 Phase 3「Schema-Aware Text-to-SQL」的核心元数据。

设计权衡与防 OOM 策略：
    - 宿主机 WSL 内存仅 7.3GB，不能使用 `pandas.read_csv()` 整表读入内存；
    - 改用 DuckDB `COPY (SELECT ... FROM read_csv(...)) TO ... (FORMAT PARQUET)` 引擎内流式转换，
      强制设置 `memory_limit='2GB'`、`threads=4` 与磁盘溢写目录 `temp_directory`，峰值内存严格受控；
    - 读取 CSV 时先用 `all_varchar=true` 再逐列 `TRY_CAST(... AS DOUBLE)`，防止 949 列超宽表中稀疏列前几千行为空导致类型推断失败。
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
from rich.console import Console

from company_agent.config import Settings

console = Console()

# Regex matching CSMAR DES lines like: "F010101A [流动比率] - 计算公式为：..."
DES_LINE_RE = re.compile(r"^\s*([A-Za-z0-9_]+)\s*\[([^\]]+)\]\s*-\s*(.+?)\s*$")


def _extract_category_from_folder(folder_name: str) -> str:
    """Clean folder name like '偿债能力092030927(仅供vip使用)' -> '偿债能力'."""
    name = re.sub(r"\(.*?\)", "", folder_name)
    name = re.sub(r"\d+$", "", name)
    return name.strip() or "综合财务指标"


def _read_text_auto(path: Path) -> list[str]:
    for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
        try:
            return path.read_text(encoding=enc).splitlines()
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace").splitlines()


def build_metric_dictionary(
    settings: Settings,
    annual_cols: list[str],
    quarterly_cols: list[str],
    annual_non_null_rates: dict[str, float],
) -> Path:
    """Merge all DES files + 字段说明.txt into a unified metric dictionary for Schema-Aware RAG."""
    fin_dir = settings.paths.financials_dir
    meta_by_cn: dict[str, dict[str, Any]] = {}

    # 1. Parse folder-specific DES files first so we capture exact financial categories
    raw_dir = fin_dir / "原始数据"
    if raw_dir.exists():
        for des_path in sorted(raw_dir.rglob("*[DES]*.txt")):
            category = _extract_category_from_folder(des_path.parent.name)
            for line in _read_text_auto(des_path):
                m = DES_LINE_RE.match(line)
                if not m:
                    continue
                code, cn_name, desc = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
                existing = meta_by_cn.get(cn_name)
                if not existing or len(desc) > len(existing["description"]):
                    meta_by_cn[cn_name] = {
                        "csmar_code": code,
                        "category": category,
                        "description": desc,
                    }

    # 2. Supplement with top-level 字段说明.txt
    top_dict = fin_dir / "字段说明.txt"
    if top_dict.exists():
        for line in _read_text_auto(top_dict):
            m = DES_LINE_RE.match(line)
            if not m:
                continue
            code, cn_name, desc = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
            if cn_name not in meta_by_cn:
                meta_by_cn[cn_name] = {
                    "csmar_code": code,
                    "category": "综合财务指标",
                    "description": desc,
                }
            elif len(desc) > len(meta_by_cn[cn_name]["description"]):
                meta_by_cn[cn_name]["description"] = desc

    # Core identifier columns manual annotations
    core_meta = {
        "stock_code": ("Stkcd", "基础标识", "6位标准化A股证券代码（前补零），全局主键"),
        "report_year": ("Year", "基础标识", "会计报表所属年份（整数）"),
        "report_date": ("Accper", "基础标识", "会计报表统计截止日期（YYYY-MM-DD）"),
        "证券代码": ("Stkcd", "基础标识", "沪、深、北证券交易所公布的证券代码"),
        "年份": ("Year", "基础标识", "会计报表所属年度"),
        "季度日期": ("Accper", "基础标识", "季度会计报表截止日期（YYYY-MM-DD）"),
        "股票简称": ("ShortName", "基础标识", "上市证券简称"),
        "报表类型编码": ("Typrep", "基础标识", "A=合并报表，B=母公司报表"),
        "公告来源": ("Source", "基础标识", "0=定期报告，1=IPO公告"),
        "行业代码": ("Indcd", "基础标识", "证监会行业分类代码"),
        "行业名称": ("Indnme", "基础标识", "证监会行业分类名称"),
        "行业代码1": ("Indcd1", "基础标识", "中国上市公司协会行业分类代码"),
        "行业名称1": ("Indnme1", "基础标识", "中国上市公司协会行业分类名称"),
    }

    annual_set = set(annual_cols)
    quarterly_set = set(quarterly_cols)
    all_cols = list(dict.fromkeys(annual_cols + quarterly_cols))

    records: list[dict[str, Any]] = []
    for col in all_cols:
        if col in core_meta:
            code, cat, desc = core_meta[col]
        elif col in meta_by_cn:
            code = meta_by_cn[col]["csmar_code"]
            cat = meta_by_cn[col]["category"]
            desc = meta_by_cn[col]["description"]
        else:
            # Handle suffixed columns like "资产负债率1" or whitespace differences
            base_col = re.sub(r"[0-9]+$", "", col).strip()
            if base_col in meta_by_cn:
                code = meta_by_cn[base_col]["csmar_code"]
                cat = meta_by_cn[base_col]["category"]
                desc = meta_by_cn[base_col]["description"]
            else:
                code, cat, desc = "", "未分类财务指标", col

        records.append(
            {
                "column_name": col,
                "csmar_code": code,
                "category": cat,
                "description": desc,
                "in_annual": col in annual_set,
                "in_quarterly": col in quarterly_set,
                "non_null_rate_annual": round(annual_non_null_rates.get(col, 0.0), 4),
            }
        )

    out_dir = settings.paths.processed_dir / "dictionary"
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / "financial_metrics_dict.parquet"
    jsonl_path = out_dir / "financial_metrics_dict.jsonl"

    pq.write_table(pa.Table.from_pylist(records), parquet_path, compression="zstd")
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    matched = sum(1 for r in records if r["csmar_code"])
    console.print(
        f"[green]✓ Financial metric dictionary built:[/green] {len(records)} metrics "
        f"({matched} matched CSMAR definitions) -> {parquet_path}"
    )
    return parquet_path


def _read_csv_header(csv_path: Path) -> list[str]:
    with open(csv_path, encoding="utf-8-sig", errors="replace") as f:
        return next(csv.reader(f))


def _create_duckdb_conn(settings: Settings) -> duckdb.DuckDBPyConnection:
    spill_dir = settings.duckdb.resolve_temp_dir()
    spill_dir.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(":memory:")
    conn.execute(f"SET memory_limit='{settings.duckdb.memory_limit}';")
    conn.execute(f"SET threads={settings.duckdb.threads};")
    conn.execute(f"SET temp_directory='{spill_dir.as_posix()}';")
    return conn


def _convert_financial_csv_to_parquet(
    settings: Settings,
    csv_path: Path,
    parquet_path: Path,
    is_quarterly: bool,
) -> tuple[list[str], int]:
    """Stream large financial CSV into typed, ZSTD-compressed Parquet using DuckDB."""
    header = _read_csv_header(csv_path)
    meta_cols = {
        "证券代码",
        "年份",
        "季度日期",
        "股票简称",
        "报表类型编码",
        "公告来源",
        "行业代码",
        "行业名称",
        "行业代码1",
        "行业名称1",
    }

    select_exprs: list[str] = [
        "LPAD(REGEXP_REPLACE(TRIM(CAST(\"证券代码\" AS VARCHAR)), '\\.0$', ''), 6, '0') AS stock_code"
    ]
    if is_quarterly:
        select_exprs.append("CAST(SUBSTR(TRIM(CAST(\"季度日期\" AS VARCHAR)), 1, 4) AS INTEGER) AS report_year")
        select_exprs.append("TRIM(CAST(\"季度日期\" AS VARCHAR)) AS report_date")
    else:
        select_exprs.append(
            "TRY_CAST(REGEXP_REPLACE(TRIM(CAST(\"年份\" AS VARCHAR)), '\\.0$', '') AS INTEGER) AS report_year"
        )

    for col in header:
        qcol = f'"{col}"'
        if col in ("证券代码", "年份", "季度日期"):
            continue
        elif col in meta_cols:
            select_exprs.append(f"NULLIF(TRIM(CAST({qcol} AS VARCHAR)), '') AS {qcol}")
        else:
            select_exprs.append(f"TRY_CAST(NULLIF(TRIM(CAST({qcol} AS VARCHAR)), '') AS DOUBLE) AS {qcol}")

    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    conn = _create_duckdb_conn(settings)
    try:
        # Read all columns as VARCHAR first so wide-table type inference never fails on sparse columns
        sql = f"""
        COPY (
            SELECT {", ".join(select_exprs)}
            FROM read_csv(
                '{csv_path.as_posix()}',
                header=true,
                all_varchar=true,
                ignore_errors=true,
                parallel=true
            )
            WHERE "证券代码" IS NOT NULL AND TRIM("证券代码") <> ''
        )
        TO '{parquet_path.as_posix()}'
        (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 50000);
        """
        conn.execute(sql)
        row_count = conn.execute(
            f"SELECT COUNT(*) FROM read_parquet('{parquet_path.as_posix()}')"
        ).fetchone()[0]
        out_cols = [
            r[0]
            for r in conn.execute(
                f"DESCRIBE SELECT * FROM read_parquet('{parquet_path.as_posix()}')"
            ).fetchall()
        ]
    finally:
        conn.close()

    size_mb = parquet_path.stat().st_size / (1024 * 1024)
    console.print(
        f"[green]✓ Converted {csv_path.name}:[/green] {row_count:,} rows × {len(out_cols)} cols "
        f"-> {parquet_path.name} ({size_mb:.1f} MB)"
    )
    return out_cols, int(row_count)


def _compute_non_null_rates(settings: Settings, parquet_path: Path, cols: list[str]) -> dict[str, float]:
    """Compute column non-null ratios in batches to keep SQL compact and memory low."""
    conn = _create_duckdb_conn(settings)
    rates: dict[str, float] = {}
    try:
        total = conn.execute(
            f"SELECT COUNT(*) FROM read_parquet('{parquet_path.as_posix()}')"
        ).fetchone()[0]
        if total == 0:
            return rates
        batch_size = 150
        for i in range(0, len(cols), batch_size):
            batch = cols[i : i + batch_size]
            exprs = [f'COUNT("{c}")::DOUBLE / {total}' for c in batch]
            row = conn.execute(
                f"SELECT {', '.join(exprs)} FROM read_parquet('{parquet_path.as_posix()}')"
            ).fetchone()
            for c, val in zip(batch, row):
                rates[c] = float(val or 0.0)
    finally:
        conn.close()
    return rates


def run_financials_etl(settings: Settings, force: bool = False) -> dict[str, Any]:
    """Run batch ETL for annual & quarterly financial tables and metric dictionary."""
    fin_dir = settings.paths.financials_dir
    out_dir = settings.paths.processed_dir / "financials"
    annual_csv = fin_dir / "年度最终合并.csv"
    quarterly_csv = fin_dir / "季度合并.csv"
    annual_pq = out_dir / "financials_annual.parquet"
    quarterly_pq = out_dir / "financials_quarterly.parquet"

    if force or not annual_pq.exists():
        console.print("[cyan]Processing 年度最终合并.csv (streaming via DuckDB)...[/cyan]")
        annual_cols, annual_rows = _convert_financial_csv_to_parquet(
            settings, annual_csv, annual_pq, is_quarterly=False
        )
    else:
        conn = _create_duckdb_conn(settings)
        annual_rows = conn.execute(f"SELECT COUNT(*) FROM read_parquet('{annual_pq.as_posix()}')").fetchone()[0]
        annual_cols = [
            r[0] for r in conn.execute(f"DESCRIBE SELECT * FROM read_parquet('{annual_pq.as_posix()}')").fetchall()
        ]
        conn.close()
        console.print(f"[yellow]Skipping existing {annual_pq.name} ({annual_rows:,} rows)[/yellow]")

    if force or not quarterly_pq.exists():
        console.print("[cyan]Processing 季度合并.csv (streaming via DuckDB)...[/cyan]")
        quarterly_cols, quarterly_rows = _convert_financial_csv_to_parquet(
            settings, quarterly_csv, quarterly_pq, is_quarterly=True
        )
    else:
        conn = _create_duckdb_conn(settings)
        quarterly_rows = conn.execute(
            f"SELECT COUNT(*) FROM read_parquet('{quarterly_pq.as_posix()}')"
        ).fetchone()[0]
        quarterly_cols = [
            r[0]
            for r in conn.execute(f"DESCRIBE SELECT * FROM read_parquet('{quarterly_pq.as_posix()}')").fetchall()
        ]
        conn.close()
        console.print(f"[yellow]Skipping existing {quarterly_pq.name} ({quarterly_rows:,} rows)[/yellow]")

    console.print("[cyan]Computing column completeness & building financial metric dictionary...[/cyan]")
    non_null_rates = _compute_non_null_rates(settings, annual_pq, annual_cols)
    dict_pq = build_metric_dictionary(settings, annual_cols, quarterly_cols, non_null_rates)

    return {
        "annual_parquet": str(annual_pq),
        "annual_rows": annual_rows,
        "annual_cols": len(annual_cols),
        "quarterly_parquet": str(quarterly_pq),
        "quarterly_rows": quarterly_rows,
        "quarterly_cols": len(quarterly_cols),
        "dictionary_parquet": str(dict_pq),
    }
