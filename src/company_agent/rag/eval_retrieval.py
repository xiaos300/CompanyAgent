"""Phase 2 受控离线检索消融评测模块（严守评测数据隔离红线）（L3 核心级注释）。

评测指标说明（面向初学者与面试复盘）：
    - **Recall@K（命中率）**：标准答案证据块 `relevant_chunk_ids` 是否出现在 Top-K 召回结果中（1 或 0，取均值）；
    - **MRR@K（Mean Reciprocal Rank，平均倒数排名）**：若首个命中证据排在第 `r` 位，则得分为 `1/r`（排第 1 得 1.0，排第 2 得 0.5，未命中得 0），
      专门衡量“核心证据排得有多靠前”，对验证 Cross-Encoder Rerank 收益最敏感！
    - **全局检索 vs 实体过滤检索**：
      1. 全局检索（无 `stock_code` 过滤）：在全部 20 家公司 5,558 条 Chunk 中裸搜，最考验检索算法硬实力；
      2. 实体路由过滤（带 `stock_code` 过滤）：模拟 Agentic RAG 先识别公司再检索的真实线上效果。
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rich.console import Console

from company_agent.config import Settings
from company_agent.rag.retriever import HybridRetriever

console = Console()


@dataclass
class AblationRow:
    experiment: str
    version: str
    mode: str
    use_rerank: bool
    use_stock_filter: bool
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    mrr_at_5: float
    avg_latency_ms: float


def _load_eval_seed(settings: Settings) -> list[dict[str, Any]]:
    """仅由离线评测模块读取 `evaluation_seed.jsonl`，严禁写入知识库。"""
    seed_path = settings.paths.annual_reports_dir / "evaluation_seed.jsonl"
    with open(seed_path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _eval_single_setting(
    retriever: HybridRetriever,
    seeds: list[dict[str, Any]],
    *,
    experiment: str,
    version: str,
    mode: str,
    use_rerank: bool,
    use_stock_filter: bool,
    top_k: int = 5,
    recall_k: int = 20,
) -> AblationRow:
    r1 = r3 = r5 = 0
    mrr_sum = 0.0
    latencies: list[float] = []

    for item in seeds:
        query = item["question"]
        gold_ids = set(item["relevant_chunk_ids"])
        stock_code = item["doc_id"].split("_")[0] if use_stock_filter else None

        t0 = time.perf_counter()
        docs = retriever.search_annual_reports(
            query,
            version=version,
            mode=mode,
            top_k=top_k,
            recall_k=recall_k,
            use_rerank=use_rerank,
            stock_code=stock_code,
        )
        latencies.append((time.perf_counter() - t0) * 1000.0)

        pred_ids = [d.doc_id for d in docs]
        first_rank = None
        for idx, cid in enumerate(pred_ids, start=1):
            if cid in gold_ids:
                first_rank = idx
                break

        if first_rank is not None:
            if first_rank <= 1:
                r1 += 1
            if first_rank <= 3:
                r3 += 1
            if first_rank <= 5:
                r5 += 1
            mrr_sum += 1.0 / first_rank

    n = max(len(seeds), 1)
    return AblationRow(
        experiment=experiment,
        version=version,
        mode=mode,
        use_rerank=use_rerank,
        use_stock_filter=use_stock_filter,
        recall_at_1=round(r1 / n, 4),
        recall_at_3=round(r3 / n, 4),
        recall_at_5=round(r5 / n, 4),
        mrr_at_5=round(mrr_sum / n, 4),
        avg_latency_ms=round(sum(latencies) / n, 2),
    )


def run_phase2_retrieval_ablation(
    settings: Settings,
    retriever: HybridRetriever,
) -> tuple[Path, list[AblationRow]]:
    """运行 Raw vs Cleaned × Dense/Sparse/Hybrid × Rerank 全套受控消融实验。"""
    seeds = _load_eval_seed(settings)
    console.print(f"[cyan]Running Phase 2 Retrieval Ablation on {len(seeds)} seed questions...[/cyan]")

    configs = [
        # 全局无过滤裸搜（5,558 条全库硬核对比）
        ("Global: Raw + Dense", "raw", "dense", False, False),
        ("Global: Raw + Sparse", "raw", "sparse", False, False),
        ("Global: Raw + Hybrid(RRF)", "raw", "hybrid", False, False),
        ("Global: Cleaned + Dense", "cleaned", "dense", False, False),
        ("Global: Cleaned + Sparse", "cleaned", "sparse", False, False),
        ("Global: Cleaned + Hybrid(RRF)", "cleaned", "hybrid", False, False),
        ("Global: Cleaned + Hybrid + Rerank", "cleaned", "hybrid", True, False),
        # 带公司代码标量过滤（模拟 Agent 实体路由后检索）
        ("Filtered: Cleaned + Dense", "cleaned", "dense", False, True),
        ("Filtered: Cleaned + Hybrid(RRF)", "cleaned", "hybrid", False, True),
        ("Filtered: Cleaned + Hybrid + Rerank", "cleaned", "hybrid", True, True),
    ]

    rows: list[AblationRow] = []
    for name, ver, mode, rerank, filt in configs:
        if rerank and retriever.reranker is None:
            continue
        row = _eval_single_setting(
            retriever,
            seeds,
            experiment=name,
            version=ver,
            mode=mode,
            use_rerank=rerank,
            use_stock_filter=filt,
        )
        rows.append(row)
        console.print(
            f"  [green]{name:36s}[/green] | R@1={row.recall_at_1:.2f} R@3={row.recall_at_3:.2f} "
            f"R@5={row.recall_at_5:.2f} MRR@5={row.mrr_at_5:.3f} | {row.avg_latency_ms:.1f}ms"
        )

    # 同时抽测方法论知识库与财务指标字典检索效果
    meth_sample = retriever.search_methodology("研发人员招聘对企业创新产出有什么影响？", top_k=3, use_rerank=True)
    dict_sample = retriever.search_financial_metrics("杜邦分析净资产收益率与偿债能力流动比率", top_k=5, use_rerank=True)

    # 输出 Markdown 评测报告
    md_lines = [
        "# CompanyAgent — Phase 2 离线检索消融评测报告",
        "",
        f"- **评测集**：`dataset/annual_reports_20/evaluation_seed.jsonl`（{len(seeds)} 题，严格隔离未入库）",
        "- **向量引擎**：Milvus Lite + BGE-M3（1024 维 Dense + 原生 Sparse 词法权重）+ RRF(k=60)",
        "- **精排模型**：`BAAI/bge-reranker-v2-m3`（本地 RTX 5060 Ti FP16，Recall@20 → Top-5）",
        "",
        "## 1. 年报检索消融对比（Raw vs Cleaned × Dense/Sparse/Hybrid × Rerank）",
        "",
        "| 实验配置 | Recall@1 | Recall@3 | Recall@5 | MRR@5 | 平均耗时 (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        md_lines.append(
            f"| {r.experiment} | {r.recall_at_1:.2%} | {r.recall_at_3:.2%} | {r.recall_at_5:.2%} | {r.mrr_at_5:.4f} | {r.avg_latency_ms:.1f} |"
        )

    md_lines += [
        "",
        "## 2. 商业分析方法论知识库检索抽检（Top-3）",
        "> Query：`研发人员招聘对企业创新产出有什么影响？`",
        "",
    ]
    for idx, d in enumerate(meth_sample, start=1):
        snippet = d.text.replace("\n", " ")[:120]
        md_lines.append(f"{idx}. **{d.citation}**（score={d.score:.4f}）：{snippet}...")

    md_lines += [
        "",
        "## 3. 国泰安财务指标字典检索抽检（Top-5，供 Phase 3 Schema-Aware Text-to-SQL）",
        "> Query：`杜邦分析净资产收益率与偿债能力流动比率`",
        "",
    ]
    for idx, d in enumerate(dict_sample, start=1):
        cat = d.metadata.get("category", "")
        code = d.metadata.get("csmar_code", "")
        rate = d.metadata.get("non_null_rate_annual", 0.0)
        md_lines.append(
            f"{idx}. `{d.citation}`（{cat} / {code} / 非空率={rate:.1%} / score={d.score:.4f}）"
        )

    out_md = settings.paths.reports_dir / "phase2_retrieval_ablation.md"
    out_json = settings.paths.reports_dir / "phase2_retrieval_ablation.json"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    out_json.write_text(json.dumps([asdict(r) for r in rows], ensure_ascii=False, indent=2), encoding="utf-8")
    console.print(f"[bold green]✓ Ablation report saved:[/bold green] {out_md}")
    return out_md, rows
