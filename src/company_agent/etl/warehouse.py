"""统一 DuckDB 分析数仓视图注册模块（L2 业务级注释）。

设计思路：
    - 数据实体以高压缩比 ZSTD Parquet 存储在 `data/processed/`（支持按年 Hive 分区裁剪与列式扫描）；
    - 本模块在 `data/warehouse/company_agent.duckdb` 中为所有 Parquet 数据源创建逻辑视图（View），
      做到“零数据拷贝、单文件统一入口”：后续 Text-to-SQL 工具只需以 `read_only=True` 打开这一个 DuckDB 文件，
      即可毫秒级联表查询财务、地址、公司主表与近 900 万条招聘数据。
"""

from __future__ import annotations

from typing import Any

import duckdb
from rich.console import Console

from company_agent.config import Settings

console = Console()


def build_duckdb_warehouse(settings: Settings) -> dict[str, Any]:
    """Register all processed Parquet tables as views in a unified DuckDB warehouse."""
    db_path = settings.paths.warehouse_path
    db_path.parent.mkdir(parents=True, exist_ok=True)
    processed = settings.paths.processed_dir

    views: dict[str, str] = {
        "financials_annual": f"read_parquet('{(processed / 'financials' / 'financials_annual.parquet').as_posix()}')",
        "financials_quarterly": f"read_parquet('{(processed / 'financials' / 'financials_quarterly.parquet').as_posix()}')",
        "financial_metrics_dict": f"read_parquet('{(processed / 'dictionary' / 'financial_metrics_dict.parquet').as_posix()}')",
        "company_addresses": f"read_parquet('{(processed / 'addresses' / 'company_addresses.parquet').as_posix()}')",
        "company_master": f"read_parquet('{(processed / 'master' / 'company_master.parquet').as_posix()}')",
        "company_aliases": f"read_parquet('{(processed / 'master' / 'company_aliases.parquet').as_posix()}')",
    }

    rec_root = processed / "recruitment"
    if list(rec_root.glob("year=*/part.parquet")):
        views["recruitment_postings"] = (
            f"read_parquet('{(rec_root / 'year=*' / 'part.parquet').as_posix()}', hive_partitioning=true)"
        )
    if (rec_root / "recruitment_company_year.parquet").exists():
        views["recruitment_company_year"] = (
            f"read_parquet('{(rec_root / 'recruitment_company_year.parquet').as_posix()}')"
        )
    if (rec_root / "recruitment_industry_year.parquet").exists():
        views["recruitment_industry_year"] = (
            f"read_parquet('{(rec_root / 'recruitment_industry_year.parquet').as_posix()}')"
        )

    conn = duckdb.connect(str(db_path))
    summary: dict[str, int] = {}
    try:
        conn.execute(f"SET memory_limit='{settings.duckdb.memory_limit}';")
        conn.execute(f"SET threads={settings.duckdb.threads};")
        for view_name, source_expr in views.items():
            conn.execute(f"CREATE OR REPLACE VIEW {view_name} AS SELECT * FROM {source_expr};")
            cnt = conn.execute(f"SELECT COUNT(*) FROM {view_name}").fetchone()[0]
            summary[view_name] = int(cnt)
            console.print(f"  [green]✓ View {view_name}:[/green] {cnt:,} rows")
    finally:
        conn.close()

    console.print(f"[bold green]✓ DuckDB warehouse ready:[/bold green] {db_path}")
    return {"warehouse_path": str(db_path), "views": summary}
