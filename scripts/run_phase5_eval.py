"""Phase 5 端到端三系统消融评测 CLI 入口。"""

from __future__ import annotations

from company_agent.agent import CompanyAgentOrchestrator
from company_agent.config import get_settings
from company_agent.eval import run_phase5_e2e_benchmark
from company_agent.models import create_embedder, create_llm_client, create_reranker
from company_agent.rag import HybridRetriever, MilvusStore


def main() -> None:
    settings = get_settings()
    llm = create_llm_client(settings)
    store = MilvusStore(settings)
    embedder = create_embedder(settings)
    reranker = create_reranker(settings)
    try:
        retriever = HybridRetriever(store=store, embedder=embedder, reranker=reranker, settings=settings)
        orchestrator = CompanyAgentOrchestrator(llm=llm, retriever=retriever, settings=settings)
        run_phase5_e2e_benchmark(settings, llm, retriever, orchestrator)
    finally:
        reranker.unload()
        embedder.unload()
        store.close()


if __name__ == "__main__":
    main()
