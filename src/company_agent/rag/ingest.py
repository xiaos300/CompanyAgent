"""离线向量化与 Milvus 批量入库编排模块（L2 业务级注释）。

核心职责：
    1. 分别将四大知识集合编码为 BGE-M3（Dense + Sparse）并批量写入 Milvus Lite：
       - `annual_reports_raw`（5,558 条原始文本编码，作为 Raw 消融基准）
       - `annual_reports_cleaned`（5,558 条轻度清洗文本编码，保留原文用于溯源展示）
       - `methodology_kb`（3 篇顶刊论文 + 5 份商业决策分析框架）
       - `financial_metrics_dict`（950 条国泰安财务指标字典）
    2. 严守防泄漏红线：仅消费 `chunks.jsonl`、方法论目录与指标字典，绝不读取任何评测题文件。
    3. 内存/显存友好：按 `encode_batch_size` 分批编码、按 `insert_batch_size` 分批入库，输出实时进度与耗时。
"""

from __future__ import annotations

import time
from typing import Any

from rich.console import Console

from company_agent.config import Settings
from company_agent.models.embedder import BaseEmbedder
from company_agent.rag.cleaner import (
    load_annual_report_chunks,
    load_financial_metrics_dict,
    load_methodology_chunks,
)
from company_agent.rag.milvus_store import MilvusStore, truncate_utf8_bytes

console = Console()


def ingest_annual_reports(
    settings: Settings,
    store: MilvusStore,
    embedder: BaseEmbedder,
    *,
    versions: tuple[str, ...] = ("raw", "cleaned"),
    recreate: bool = False,
    encode_batch_size: int = 32,
) -> dict[str, Any]:
    """将 20 家上市公司 5,558 条年报 Chunk 按 Raw / Cleaned 双版本分别编码入库。"""
    chunks = load_annual_report_chunks(settings)
    console.print(f"[cyan]Loaded {len(chunks):,} annual report chunks (20 companies).[/cyan]")

    results: dict[str, Any] = {}
    cols = settings.milvus.collections

    for ver in versions:
        col_name = cols.annual_reports_raw if ver == "raw" else cols.annual_reports_cleaned
        if not recreate and store.has_collection(col_name) and store.collection_count(col_name) == len(chunks):
            console.print(f"[yellow]Skipping existing {col_name} ({len(chunks):,} rows)[/yellow]")
            results[col_name] = {"rows": len(chunks), "skipped": True}
            continue

        t0 = time.perf_counter()
        store.ensure_annual_report_collection(col_name, recreate=True)
        texts_to_encode = [c.text if ver == "raw" else c.cleaned_text for c in chunks]
        console.print(f"[cyan]Encoding & ingesting {col_name} ({len(chunks):,} chunks)...[/cyan]")

        total_inserted = 0
        # 外层分大块（512 条）编码 + 落盘，防止整库 Dense 矩阵长时间驻留内存
        mega_batch = 512
        for start in range(0, len(chunks), mega_batch):
            sub_chunks = chunks[start : start + mega_batch]
            sub_texts = texts_to_encode[start : start + mega_batch]
            emb = embedder.encode(sub_texts, batch_size=encode_batch_size, return_sparse=True)

            rows = []
            for rec, d_vec, s_vec in zip(sub_chunks, emb.dense, emb.sparse):
                # 无论 Raw 还是 Cleaned 版本，存储的展示字段 `text` 均保留原文以确保引用核对不失真
                rows.append(
                    {
                        "chunk_id": rec.chunk_id,
                        "doc_id": rec.doc_id,
                        "company": truncate_utf8_bytes(rec.company, 250),
                        "company_short": truncate_utf8_bytes(rec.company_short, 60),
                        "stock_code": rec.stock_code,
                        "report_year": rec.report_year,
                        "page_number": rec.page_number,
                        "citation": truncate_utf8_bytes(rec.citation, 500),
                        "text_status": rec.text_status,
                        "text": truncate_utf8_bytes(rec.text, 8000),
                        "dense_vector": d_vec,
                        "sparse_vector": s_vec if s_vec else {0: 1e-6},
                    }
                )
            total_inserted += store.insert_batch(col_name, rows)
            console.print(f"  progress [{col_name}]: {total_inserted:,} / {len(chunks):,}")

        elapsed = round(time.perf_counter() - t0, 2)
        console.print(f"[green]✓ Ingested {col_name}:[/green] {total_inserted:,} rows in {elapsed}s")
        results[col_name] = {"rows": total_inserted, "elapsed_seconds": elapsed}

    return results


def ingest_methodology_kb(
    settings: Settings,
    store: MilvusStore,
    embedder: BaseEmbedder,
    *,
    recreate: bool = False,
    encode_batch_size: int = 32,
) -> dict[str, Any]:
    """将商业分析方法论知识库（顶刊论文 + 分析框架）切分编码入库。"""
    col_name = settings.milvus.collections.methodology_kb
    chunks = load_methodology_chunks(settings)
    if not recreate and store.has_collection(col_name) and store.collection_count(col_name) == len(chunks):
        console.print(f"[yellow]Skipping existing {col_name} ({len(chunks):,} rows)[/yellow]")
        return {"collection": col_name, "rows": len(chunks), "skipped": True}

    t0 = time.perf_counter()
    store.ensure_methodology_collection(col_name, recreate=True)
    console.print(f"[cyan]Encoding & ingesting {col_name} ({len(chunks):,} chunks)...[/cyan]")
    emb = embedder.encode([c.text for c in chunks], batch_size=encode_batch_size, return_sparse=True)

    rows = []
    for rec, d_vec, s_vec in zip(chunks, emb.dense, emb.sparse):
        rows.append(
            {
                "chunk_id": rec.chunk_id,
                "doc_id": rec.doc_id,
                "doc_type": rec.doc_type,
                "title": truncate_utf8_bytes(rec.title, 500),
                "page_number": rec.page_number,
                "domain_tags": truncate_utf8_bytes(rec.domain_tags, 500),
                "applicable_tables": truncate_utf8_bytes(rec.applicable_tables, 500),
                "citation": truncate_utf8_bytes(rec.citation, 500),
                "text": truncate_utf8_bytes(rec.text, 8000),
                "dense_vector": d_vec,
                "sparse_vector": s_vec if s_vec else {0: 1e-6},
            }
        )
    inserted = store.insert_batch(col_name, rows)
    elapsed = round(time.perf_counter() - t0, 2)
    console.print(f"[green]✓ Ingested {col_name}:[/green] {inserted:,} rows in {elapsed}s")
    return {"collection": col_name, "rows": inserted, "elapsed_seconds": elapsed}


def ingest_financial_metrics_dict(
    settings: Settings,
    store: MilvusStore,
    embedder: BaseEmbedder,
    *,
    recreate: bool = False,
    encode_batch_size: int = 32,
) -> dict[str, Any]:
    """将 950 条国泰安财务指标字典编码入库，支撑 Schema-Aware Text-to-SQL 动态选列。"""
    col_name = settings.milvus.collections.financial_metrics_dict
    items = load_financial_metrics_dict(settings)
    if not recreate and store.has_collection(col_name) and store.collection_count(col_name) == len(items):
        console.print(f"[yellow]Skipping existing {col_name} ({len(items):,} rows)[/yellow]")
        return {"collection": col_name, "rows": len(items), "skipped": True}

    t0 = time.perf_counter()
    store.ensure_metrics_dict_collection(col_name, recreate=True)
    console.print(f"[cyan]Encoding & ingesting {col_name} ({len(items):,} metrics)...[/cyan]")
    emb = embedder.encode([it["text"] for it in items], batch_size=encode_batch_size, return_sparse=True)

    rows = []
    for it, d_vec, s_vec in zip(items, emb.dense, emb.sparse):
        rows.append(
            {
                "metric_id": it["metric_id"],
                "column_name": truncate_utf8_bytes(it["column_name"], 250),
                "csmar_code": truncate_utf8_bytes(it["csmar_code"], 60),
                "category": truncate_utf8_bytes(it["category"], 120),
                "in_annual": it["in_annual"],
                "in_quarterly": it["in_quarterly"],
                "non_null_rate_annual": it["non_null_rate_annual"],
                "tables": truncate_utf8_bytes(it["tables"], 120),
                "description": truncate_utf8_bytes(it["description"], 4000),
                "text": truncate_utf8_bytes(it["text"], 6000),
                "dense_vector": d_vec,
                "sparse_vector": s_vec if s_vec else {0: 1e-6},
            }
        )
    inserted = store.insert_batch(col_name, rows)
    elapsed = round(time.perf_counter() - t0, 2)
    console.print(f"[green]✓ Ingested {col_name}:[/green] {inserted:,} rows in {elapsed}s")
    return {"collection": col_name, "rows": inserted, "elapsed_seconds": elapsed}
