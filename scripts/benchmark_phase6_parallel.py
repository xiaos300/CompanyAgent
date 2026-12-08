"""Phase 6 真实环境串行 vs 并发多源工具加速比实测脚本（L2 业务级注释）。

用途：
    使用真实本地 RTX 5060 Ti (BGE-M3 + bge-reranker-v2-m3) + DuckDB 统一数仓 + DeepSeek API，
    对同一道 5 源全开深度决策题，先后执行 `parallel_tools=False`（V1 串行）与 `parallel_tools=True`（V2 并发），
    并将真实工具耗时、端到端耗时、加速比与输出一致性写入 `data/reports/phase6_parallel_benchmark.md`。
"""

from __future__ import annotations

import json
from pathlib import Path

from company_agent.agent import CompanyAgentOrchestrator
from company_agent.config import get_settings
from company_agent.models import create_embedder, create_llm_client, create_reranker
from company_agent.rag import HybridRetriever, MilvusStore
from company_agent.tools import EntityResolver

BENCHMARK_QUERIES = [
    (
        "Q1_5source_deep",
        "请结合商业分析方法论、2019年年报业务披露、2019-2024年财务表现（营收/净利润/研发费用/ROE）、"
        "研发与AI人才招聘趋势以及空间区域布局，全面评估中科创达（300496）的创新扩张质量，并精确计算2019至2024年营业收入CAGR。",
    ),
    (
        "Q2_2comp_compare",
        "对比中科创达（300496）与同花顺（300033）在2019年至2024年的研发招聘占比、有效平均月薪、空间区域布局以及营业收入增长表现。",
    ),
]


def main() -> None:
    settings = get_settings()
    llm = create_llm_client(settings)
    store = MilvusStore(settings)
    embedder = create_embedder(settings)
    reranker = create_reranker(settings)
    retriever = HybridRetriever(store=store, embedder=embedder, reranker=reranker, settings=settings)
    resolver = EntityResolver(settings)

    try:
        orch_serial = CompanyAgentOrchestrator(
            llm=llm, retriever=retriever, resolver=resolver, settings=settings, parallel_tools=False
        )
        orch_parallel = CompanyAgentOrchestrator(
            llm=llm, retriever=retriever, resolver=resolver, settings=settings, parallel_tools=True
        )

        # 预热一次本地模型与 DuckDB 文件页缓存，确保串行/并发对比绝对公平
        _ = retriever.search_methodology("研发创新", top_k=1, use_rerank=True)

        rows = []
        for qid, qtext in BENCHMARK_QUERIES:
            res_s = orch_serial.invoke(qtext, max_retries=0)
            res_p = orch_parallel.invoke(qtext, max_retries=0)

            tr_s = next((t for t in res_s.trace if t.get("node") == "execute_tools"), {})
            tr_p = next((t for t in res_p.trace if t.get("node") == "execute_tools"), {})

            tool_s = float(tr_s.get("latency_ms", 0.0))
            tool_p = float(tr_p.get("latency_ms", 0.0))
            speedup = round(tool_s / tool_p, 2) if tool_p > 0 else 1.0
            saved_pct = round((tool_s - tool_p) / tool_s * 100.0, 1) if tool_s > 0 else 0.0

            row = {
                "qid": qid,
                "tools_count": len(tr_p.get("executed") or []),
                "tools": tr_p.get("executed") or [],
                "serial_tool_ms": tool_s,
                "parallel_tool_ms": tool_p,
                "parallel_sum_tool_ms": float(tr_p.get("sum_tool_ms", 0.0)),
                "tool_speedup": speedup,
                "tool_latency_reduction_pct": saved_pct,
                "serial_e2e_ms": res_s.latency_ms,
                "parallel_e2e_ms": res_p.latency_ms,
                "citations_match": set(res_s.citations) == set(res_p.citations),
            }
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False))

        out_json = settings.paths.reports_dir / "phase6_parallel_benchmark.json"
        out_md = settings.paths.reports_dir / "phase6_parallel_benchmark.md"
        out_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

        lines = [
            "# Phase 6 多源工具串行 vs 并发实测压测报告",
            "",
            "> 硬件环境：NVIDIA RTX 5060 Ti 8GB（BGE-M3 + bge-reranker-v2-m3 单卡 GPU 互斥锁）+ DuckDB 2GB 内存封顶 + DeepSeek 云端 API。",
            "",
            "| 场景 | 并发工具数 | 串行 Node 2 耗时 (ms) | 并发 Node 2 耗时 (ms) | 工具阶段降幅 | 加速比 | 串行端到端 (ms) | 并发端到端 (ms) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in rows:
            lines.append(
                f"| `{r['qid']}` | {r['tools_count']} | {r['serial_tool_ms']:.1f} | "
                f"**{r['parallel_tool_ms']:.1f}** | **-{r['tool_latency_reduction_pct']:.1f}%** | "
                f"**{r['tool_speedup']:.2f}x** | {r['serial_e2e_ms']:.1f} | {r['parallel_e2e_ms']:.1f} |"
            )
        out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Saved report -> {out_md}")
    finally:
        reranker.unload()
        embedder.unload()
        store.close()


if __name__ == "__main__":
    main()

