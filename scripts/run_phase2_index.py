"""Phase 2 离线向量入库与检索消融评测 CLI 入口。"""

from __future__ import annotations

import json
import time

import typer
from rich.console import Console

from company_agent.config import get_settings
from company_agent.models import create_embedder, create_reranker
from company_agent.rag.eval_retrieval import run_phase2_retrieval_ablation
from company_agent.rag.ingest import (
    ingest_annual_reports,
    ingest_financial_metrics_dict,
    ingest_methodology_kb,
)
from company_agent.rag.milvus_store import MilvusStore
from company_agent.rag.retriever import HybridRetriever

app = typer.Typer(help="CompanyAgent Phase 2 Milvus Ingestion & Retrieval Ablation CLI")
console = Console()


@app.command()
def run(
    stage: str = typer.Option(
        "all",
        help="Stage to run: ingest | eval | all",
    ),
    recreate: bool = typer.Option(False, help="Drop and recreate existing Milvus collections"),
    batch_size: int = typer.Option(32, help="Embedding GPU batch size (16-32 recommended for 8GB VRAM)"),
) -> None:
    t0 = time.perf_counter()
    settings = get_settings()
    store = MilvusStore(settings)
    embedder = create_embedder(settings)
    summary: dict = {}

    try:
        if stage in ("ingest", "all"):
            console.rule("[bold blue]Phase 2 Stage 1/3: Annual Reports (Raw + Cleaned) -> Milvus")
            summary["annual_reports"] = ingest_annual_reports(
                settings, store, embedder, recreate=recreate, encode_batch_size=batch_size
            )
            console.rule("[bold blue]Phase 2 Stage 2/3: Methodology KB -> Milvus")
            summary["methodology_kb"] = ingest_methodology_kb(
                settings, store, embedder, recreate=recreate, encode_batch_size=batch_size
            )
            console.rule("[bold blue]Phase 2 Stage 3/3: Financial Metrics Dictionary (950) -> Milvus")
            summary["financial_metrics_dict"] = ingest_financial_metrics_dict(
                settings, store, embedder, recreate=recreate, encode_batch_size=batch_size
            )

        if stage in ("eval", "all"):
            console.rule("[bold blue]Phase 2 Ablation Evaluation (Dense / Sparse / Hybrid / Rerank)")
            reranker = create_reranker(settings)
            try:
                retriever = HybridRetriever(store=store, embedder=embedder, reranker=reranker, settings=settings)
                report_path, _ = run_phase2_retrieval_ablation(settings, retriever)
                summary["ablation_report"] = str(report_path)
            finally:
                reranker.unload()
    finally:
        embedder.unload()
        store.close()

    elapsed = round(time.perf_counter() - t0, 2)
    summary["elapsed_seconds"] = elapsed
    out_path = settings.paths.reports_dir / f"phase2_{stage}_summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    console.print(f"\n[bold green]Phase 2 ({stage}) finished in {elapsed}s![/bold green]")


if __name__ == "__main__":
    app()
