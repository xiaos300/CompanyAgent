"""CLI entrypoint for Phase 1 Batch ETL & DuckDB Warehouse Construction."""

from __future__ import annotations

import json
import time
from typing import Optional

import typer
from rich.console import Console

from company_agent.config import get_settings
from company_agent.etl.addresses import run_addresses_etl
from company_agent.etl.audit import run_phase1_audit
from company_agent.etl.company_master import build_company_master
from company_agent.etl.financials import run_financials_etl
from company_agent.etl.methodology import build_methodology_kb
from company_agent.etl.recruitment import run_recruitment_etl
from company_agent.etl.warehouse import build_duckdb_warehouse

app = typer.Typer(help="CompanyAgent Phase 1 Batch ETL Pipeline")
console = Console()


@app.command()
def run(
    stage: str = typer.Option(
        "all",
        help="Stage to run: financials | addresses | master | recruitment | warehouse | all",
    ),
    years: Optional[str] = typer.Option(
        None,
        help="Optional comma-separated years for recruitment stage (e.g. 2019,2020)",
    ),
    force: bool = typer.Option(False, help="Force rebuild existing Parquet files"),
) -> None:
    t0 = time.time()
    settings = get_settings()
    report: dict = {}

    if stage in ("financials", "all"):
        console.rule("[bold blue]Stage 1/5: Financial Panels & Metric Dictionary")
        report["financials"] = run_financials_etl(settings, force=force)

    if stage in ("addresses", "all"):
        console.rule("[bold blue]Stage 2/5: Listed Company Spatial Addresses")
        report["addresses"] = run_addresses_etl(settings, force=force)

    if stage in ("master", "all"):
        console.rule("[bold blue]Stage 3/5: Unified Company Master & Alias Map")
        report["master"] = build_company_master(settings)

    if stage in ("recruitment", "all"):
        console.rule("[bold blue]Stage 4/5: Full Recruitment Big Data (Year-by-Year Batch ETL)")
        year_list = [int(y.strip()) for y in years.split(",") if y.strip()] if years else None
        report["recruitment"] = run_recruitment_etl(settings, years=year_list, force=force)

    if stage in ("warehouse", "all"):
        console.rule("[bold blue]Stage 5/7: Unified DuckDB Warehouse Views")
        report["warehouse"] = build_duckdb_warehouse(settings)

    if stage in ("methodology", "all"):
        console.rule("[bold blue]Stage 6/7: Enterprise Analysis Methodology KB")
        report["methodology"] = build_methodology_kb(settings)

    if stage in ("audit", "all"):
        console.rule("[bold blue]Stage 7/7: Phase 1 Data Quality & Integrity Audit")
        audit_path = run_phase1_audit(settings)
        report["audit_report"] = str(audit_path)

    elapsed = round(time.time() - t0, 2)
    report["elapsed_seconds"] = elapsed
    report_path = settings.paths.reports_dir / f"phase1_etl_{stage}_summary.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    console.print(f"\n[bold green]Done in {elapsed}s![/bold green] Summary saved to {report_path}")


if __name__ == "__main__":
    app()
