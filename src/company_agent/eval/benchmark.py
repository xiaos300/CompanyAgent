"""Phase 5 端到端三系统消融评测基准（L3 核心级注释）。

评测定位（简历核心量化指标来源）：
    在严格隔离的两套评测集上，端到端横向对比 3 套系统的真实表现：
    - **System A（Naive Dense RAG）**：使用 `annual_reports_raw` + 纯 Dense Top-5 召回 → DeepSeek 直接回答（无清洗、无 Hybrid、无 Rerank、无 DuckDB 工具、无沙箱）；
    - **System B（Hybrid + Rerank RAG）**：使用 `annual_reports_cleaned` + BGE-M3 Hybrid(RRF) + `bge-reranker-v2-m3` Top-5 → DeepSeek 回答（二阶段精排，但无 Agent 规划与结构化数仓工具）；
    - **System C（CompanyAgent LangGraph Agentic RAG）**：完整 5 节点状态机（实体消歧 + Planner 路由 + 方法论/年报/招聘/空间/949列SQL + CRAG 反思重试 + AST 安全沙箱 + STAR-V 强制溯源）。

评测数据集（严格隔离，绝不入库）：
    1. **Suite 1**：`dataset/annual_reports_20/evaluation_seed.jsonl`（10 题，2019 年报精确查找）
    2. **Suite 2**：`data/eval/multi_source_benchmark.jsonl`（6 题，跨多年财务 CAGR、949 列宽表比率、历史曾用名+招聘、空间分离与 5 源深度决策）

评测指标：
    - **Fact / Answer Accuracy**：是否命中全部核验事实组（确定性规则判分，客观可复现，避免 LLM-as-a-Judge 裁判漂移）；
    - **Citation Rate**：回答中是否包含明确来源标注（`[来源:` / `PDF第` / `DuckDB` / `年报`）；
    - **Avg Latency (s)** & **Avg Tokens**：端到端成本与耗时对比。
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rich.console import Console

from company_agent.agent import CompanyAgentOrchestrator
from company_agent.config import Settings
from company_agent.models.llm import LLMClient
from company_agent.rag.retriever import HybridRetriever

console = Console()

_CITATION_RE = re.compile(r"(\[来源|\[\d+\]|参考来源|PDF\s*第\s*\d+\s*页|DuckDB|沙箱|方法论|年报)", re.IGNORECASE)


@dataclass
class SystemEvalSummary:
    system_name: str
    suite1_accuracy: float
    suite1_citation_rate: float
    suite2_accuracy: float
    suite2_citation_rate: float
    overall_accuracy: float
    avg_latency_sec: float
    avg_tokens: float
    details_count: int


def normalize_answer_text(text: str) -> str:
    """标准化中英文空白与全角字符，减少格式差异造成的误判。"""
    return re.sub(r"\s+", "", (text or "").replace("，", ",").replace("％", "%")).lower()


def check_required_groups(answer: str, groups: list[list[str]]) -> bool:
    """检查回答是否满足全部事实组（每组只需命中任一等价表达，如 17.42 亿或 1,741,800,000）。"""
    norm = normalize_answer_text(answer)
    for grp in groups:
        if not any(normalize_answer_text(tok) in norm for tok in grp):
            return False
    return True


def has_citation(answer: str) -> bool:
    return bool(_CITATION_RE.search(answer or ""))


def _run_plain_rag_answer(
    llm: LLMClient,
    retriever: HybridRetriever,
    question: str,
    *,
    version: str,
    mode: str,
    use_rerank: bool,
) -> tuple[str, int, float]:
    """System A / System B 基线问答流水线（无 Agent 规划、无 DuckDB SQL、无沙箱）。"""
    t0 = time.perf_counter()
    docs = retriever.search_annual_reports(
        question,
        version=version,
        mode=mode,
        top_k=5,
        recall_k=20,
        use_rerank=use_rerank,
    )
    ctx = "\n\n".join(f"[{d.citation}]\n{d.text[:800]}" for d in docs)
    resp = llm.chat(
        messages=[
            {
                "role": "system",
                "content": (
                    "你是企业年报问答助手。仅根据提供的参考片段回答用户问题，"
                    "并在答案后标注来源（如 [来源: ...]）。若参考片段中没有相关信息，请直接说明资料不足，严禁编造。"
                ),
            },
            {"role": "user", "content": f"参考片段：\n{ctx}\n\n问题：{question}"},
        ],
        temperature=0.0,
        max_tokens=1000,
    )
    elapsed = round(time.perf_counter() - t0, 2)
    return resp.content, resp.total_tokens, elapsed


def load_benchmark_suites(settings: Settings) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    seed_path = settings.paths.annual_reports_dir / "evaluation_seed.jsonl"
    multi_path = settings.paths.reports_dir.parent / "eval" / "multi_source_benchmark.jsonl"

    suite1 = [json.loads(l) for l in seed_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    suite2 = [json.loads(l) for l in multi_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return suite1, suite2


def run_phase5_e2e_benchmark(
    settings: Settings,
    llm: LLMClient,
    retriever: HybridRetriever,
    orchestrator: CompanyAgentOrchestrator,
) -> tuple[Path, list[SystemEvalSummary]]:
    """运行 3 套系统 × 2 大评测集（共 16 题）真实端到端对比实验并输出 Markdown/JSON 报告。"""
    suite1, suite2 = load_benchmark_suites(settings)
    systems = [
        ("A. Naive Dense RAG (Raw)", "naive"),
        ("B. Hybrid + Rerank RAG (Cleaned)", "hybrid_rerank"),
        ("C. CompanyAgent (LangGraph Agentic RAG)", "agentic"),
    ]

    summaries: list[SystemEvalSummary] = []
    all_records: dict[str, list[dict[str, Any]]] = {}

    for sys_label, sys_key in systems:
        console.rule(f"[bold cyan]Evaluating {sys_label}")
        records: list[dict[str, Any]] = []
        s1_ok = s1_cit = s2_ok = s2_cit = 0
        total_lat = 0.0
        total_tok = 0

        # Suite 1: 10 条年报精确查找题
        for item in suite1:
            q = item["question"]
            ref = item["reference_answer"]
            if sys_key == "naive":
                ans, tok, lat = _run_plain_rag_answer(
                    llm, retriever, q, version="raw", mode="dense", use_rerank=False
                )
            elif sys_key == "hybrid_rerank":
                ans, tok, lat = _run_plain_rag_answer(
                    llm, retriever, q, version="cleaned", mode="hybrid", use_rerank=True
                )
            else:
                res = orchestrator.invoke(q, max_retries=1)
                ans, tok, lat = res.answer, res.total_tokens, round(res.latency_ms / 1000.0, 2)

            ok = check_required_groups(ans, [[ref]])
            cit = has_citation(ans)
            s1_ok += int(ok)
            s1_cit += int(cit)
            total_lat += lat
            total_tok += tok
            records.append(
                {"suite": "seed_10", "id": item["id"], "ok": ok, "citation": cit, "latency_sec": lat, "tokens": tok}
            )
            console.print(f"  [dim]seed {item['id']}:[/dim] ok={ok} cit={cit} ({lat}s)")

        # Suite 2: 6 条跨源多跳与计算题
        for item in suite2:
            q = item["question"]
            groups = item["required_any_groups"]
            if sys_key == "naive":
                ans, tok, lat = _run_plain_rag_answer(
                    llm, retriever, q, version="raw", mode="dense", use_rerank=False
                )
            elif sys_key == "hybrid_rerank":
                ans, tok, lat = _run_plain_rag_answer(
                    llm, retriever, q, version="cleaned", mode="hybrid", use_rerank=True
                )
            else:
                res = orchestrator.invoke(q, max_retries=1)
                ans, tok, lat = res.answer, res.total_tokens, round(res.latency_ms / 1000.0, 2)

            ok = check_required_groups(ans, groups)
            cit = has_citation(ans)
            s2_ok += int(ok)
            s2_cit += int(cit)
            total_lat += lat
            total_tok += tok
            records.append(
                {
                    "suite": "multi_source_6",
                    "id": item["id"],
                    "category": item["category"],
                    "ok": ok,
                    "citation": cit,
                    "latency_sec": lat,
                    "tokens": tok,
                    "answer_preview": ans[:300],
                }
            )
            console.print(f"  [green]multi {item['id']} ({item['category']}):[/green] ok={ok} cit={cit} ({lat}s)")

        n1, n2 = len(suite1), len(suite2)
        ntot = n1 + n2
        summary = SystemEvalSummary(
            system_name=sys_label,
            suite1_accuracy=round(s1_ok / n1, 4),
            suite1_citation_rate=round(s1_cit / n1, 4),
            suite2_accuracy=round(s2_ok / n2, 4),
            suite2_citation_rate=round(s2_cit / n2, 4),
            overall_accuracy=round((s1_ok + s2_ok) / ntot, 4),
            avg_latency_sec=round(total_lat / ntot, 2),
            avg_tokens=round(total_tok / ntot, 1),
            details_count=ntot,
        )
        summaries.append(summary)
        all_records[sys_key] = records

    # 生成 Markdown 终版消融报表
    md = [
        "# CompanyAgent — Phase 5 端到端三系统消融评测报告",
        "",
        "- **评测模型**：DeepSeek (`deepseek-chat`) + 本地 RTX 5060 Ti FP16 (`BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3`)",
        f"- **评测集（严格隔离未入库）**：Suite 1 年报事实题（{len(suite1)} 题）+ Suite 2 跨源多跳/财务计算/别名/空间题（{len(suite2)} 题），共 {len(suite1)+len(suite2)} 题",
        "",
        "## 1. 端到端核心指标对比",
        "",
        "| 系统架构 | Suite 1 年报查找准确率 | Suite 2 跨源多跳/计算准确率 | 综合准确率 | 引用溯源率 (Suite 1/2) | 平均耗时 (s) | 平均 Token |",
        "| :--- | ---: | ---: | ---: | :---: | ---: | ---: |",
    ]
    for s in summaries:
        md.append(
            f"| **{s.system_name}** | {s.suite1_accuracy:.1%} | {s.suite2_accuracy:.1%} | **{s.overall_accuracy:.1%}** "
            f"| {s.suite1_citation_rate:.0%} / {s.suite2_citation_rate:.0%} | {s.avg_latency_sec:.2f} | {s.avg_tokens:,.0f} |"
        )

    md += [
        "",
        "## 2. Suite 2（跨源多跳与计算）逐题胜负明细",
        "",
        "| 题号 | 考察能力 | Naive Dense RAG | Hybrid+Rerank RAG | **CompanyAgent (Agentic)** |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ]
    for idx, item in enumerate(suite2):
        r_a = all_records["naive"][len(suite1) + idx]["ok"]
        r_b = all_records["hybrid_rerank"][len(suite1) + idx]["ok"]
        r_c = all_records["agentic"][len(suite1) + idx]["ok"]
        icon = lambda b: "✅" if b else "❌"
        md.append(f"| `{item['id']}` | {item['category']} | {icon(r_a)} | {icon(r_b)} | **{icon(r_c)}** |")

    out_md = settings.paths.reports_dir / "phase5_e2e_benchmark.md"
    out_json = settings.paths.reports_dir / "phase5_e2e_benchmark.json"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    out_json.write_text(
        json.dumps(
            {"summaries": [asdict(s) for s in summaries], "records": all_records},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    console.print(f"\n[bold green]✓ Phase 5 Benchmark saved -> {out_md}[/bold green]")
    return out_md, summaries
