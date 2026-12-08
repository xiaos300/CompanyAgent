"""Phase 4 真实 DeepSeek API 多源异构 Agentic RAG 端到端联调演示脚本。"""

from __future__ import annotations

import json

from rich.console import Console

from company_agent.agent import CompanyAgentOrchestrator
from company_agent.config import get_settings
from company_agent.models import create_embedder, create_llm_client, create_reranker
from company_agent.rag import HybridRetriever, MilvusStore

console = Console()

DEMO_QUERIES = [
    "请根据江化微（603078）2019年年报，简要介绍报告期内公司主要销售客户的客户集中度情况。",
    (
        "请结合商业分析方法论、2019年年报业务披露、2019-2024年财务表现（营收/净利润/研发费用/ROE）、"
        "研发与AI人才招聘趋势以及空间区域布局，全面评估中科创达（300496）的创新扩张质量，"
        "精确计算2019至2024年营业收入复合年均增长率(CAGR)，并给出面向商务合作方的决策建议。"
    ),
]


def main() -> None:
    settings = get_settings()
    llm = create_llm_client(settings)
    store = MilvusStore(settings)
    embedder = create_embedder(settings)
    reranker = create_reranker(settings)

    outputs = []
    try:
        retriever = HybridRetriever(store=store, embedder=embedder, reranker=reranker, settings=settings)
        orch = CompanyAgentOrchestrator(llm=llm, retriever=retriever, settings=settings)

        for idx, q in enumerate(DEMO_QUERIES, start=1):
            console.rule(f"[bold magenta]Phase 4 Live Agentic RAG Demo {idx}/{len(DEMO_QUERIES)}")
            console.print(f"[bold]Question:[/bold] {q}")
            res = orch.invoke(q, max_retries=1)
            console.print(
                f"[green]type={res.query_type} | retries={res.retry_count} | "
                f"tokens={res.total_tokens} | latency={res.latency_ms}ms[/green]"
            )
            console.print("[cyan]Trace:[/cyan]", [t["node"] for t in res.trace])
            if res.calc_results:
                console.print("[cyan]Sandbox Calcs:[/cyan]", res.calc_results)
            if res.sql_executed:
                console.print(f"[dim]SQL:\n{res.sql_executed}[/dim]")
            console.print(f"\n[bold]Answer Preview (first 900 chars):[/bold]\n{res.answer[:900]}\n")

            outputs.append(
                {
                    "question": res.question,
                    "query_type": res.query_type,
                    "resolved_companies": res.resolved_companies,
                    "plan": res.plan,
                    "sql_executed": res.sql_executed,
                    "calc_results": res.calc_results,
                    "retry_count": res.retry_count,
                    "citations": res.citations,
                    "trace": res.trace,
                    "total_tokens": res.total_tokens,
                    "latency_ms": res.latency_ms,
                    "answer": res.answer,
                }
            )
    finally:
        reranker.unload()
        embedder.unload()
        store.close()

    out_path = settings.paths.reports_dir / "phase4_live_agent_demo.json"
    out_path.write_text(json.dumps(outputs, ensure_ascii=False, indent=2), encoding="utf-8")
    console.print(f"[bold green]Saved Phase 4 live agent demo -> {out_path}[/bold green]")


if __name__ == "__main__":
    main()
