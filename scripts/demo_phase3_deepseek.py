"""Phase 3 真实 DeepSeek API 端到端 Schema-Aware Text-to-SQL 联调验证脚本。"""

from __future__ import annotations

import json

from rich.console import Console

from company_agent.config import get_settings
from company_agent.models import create_embedder, create_llm_client, create_reranker
from company_agent.rag import HybridRetriever, MilvusStore
from company_agent.tools import EntityResolver, SchemaAwareSQLEngine

console = Console()

TEST_QUESTIONS = [
    "查询中科创达2019年至2024年的营业收入、净利润、研发费用、净资产收益率和资产负债率。",
    "对比中科创达与同花顺2019年至2024年每年的总招聘岗位数、研发岗位占比和有效平均月薪。",
    "找出广东省内注册地与办公地分离距离最远的前5家上市公司，列出简称、城市、行业和距离公里数。",
]


def main() -> None:
    settings = get_settings()
    llm = create_llm_client(settings)
    store = MilvusStore(settings)
    embedder = create_embedder(settings)
    reranker = create_reranker(settings)
    resolver = EntityResolver(settings)

    results_dump = []
    try:
        retriever = HybridRetriever(store=store, embedder=embedder, reranker=reranker, settings=settings)
        engine = SchemaAwareSQLEngine(retriever=retriever, llm=llm, resolver=resolver, settings=settings)

        for idx, q in enumerate(TEST_QUESTIONS, start=1):
            console.rule(f"[bold cyan]Live DeepSeek Text-to-SQL Test {idx}/3")
            console.print(f"[bold]Q:[/bold] {q}")
            res = engine.query(q, max_retries=2)
            console.print(
                f"[green]success={res.success}[/green] | attempts={res.attempts} | "
                f"rows={res.row_count} | latency={res.latency_ms}ms"
            )
            console.print(f"[dim]SQL:\n{res.sql}[/dim]")
            for r in res.rows[:5]:
                console.print("  ", r)
            if res.error_history:
                console.print("[yellow]Errors recovered:[/yellow]", res.error_history)
            results_dump.append(
                {
                    "question": q,
                    "success": res.success,
                    "attempts": res.attempts,
                    "row_count": res.row_count,
                    "latency_ms": res.latency_ms,
                    "sql": res.sql,
                    "sample_rows": res.rows[:5],
                    "error_history": res.error_history,
                }
            )
    finally:
        reranker.unload()
        embedder.unload()
        store.close()

    out = settings.paths.reports_dir / "phase3_live_sql_demo.json"
    out.write_text(json.dumps(results_dump, ensure_ascii=False, indent=2), encoding="utf-8")
    console.print(f"\n[bold green]Saved live DeepSeek verification -> {out}[/bold green]")


if __name__ == "__main__":
    main()
