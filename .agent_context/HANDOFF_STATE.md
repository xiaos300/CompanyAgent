# HANDOFF_STATE — Compact AI Session Bootstrap

- **Updated**: 2026-12-08
- **Current Phase**: PHASE 6 COMPLETE & VERIFIED (`32/32 pytest` across Phases 1–6; SQLite WAL session/feedback/observability store + GPU-safe parallel Node 2 execution + live Serial vs Parallel benchmark)
- **Next Phase**: Phase 7 (Trusted BYOD Dynamic PDF Ingestion with PyMuPDF+pdfplumber table-aware parsing, Trust-Tiered Milvus Isolation, DuckDB Cross-Source Financial Reconciliation anti-poisoning gate, Indirect Prompt Injection defense, and 10-case adversarial red-team benchmark) -> Phase 8 (Deep Research LangGraph parallel multi-expert + HITL + Critic + self-contained HTML/Markdown report export)

## Locked Decisions Summary (see `DECISIONS.md`)
- Positioning: Enterprise Intelligence & Business Decision Support (`企业智能分析与商业决策辅助`)
- Cold/Hot Tiering: Keep all 8.99M recruitment rows in DuckDB/Parquet (4–21ms query); NEVER vectorize them.
- Models: LLM = DeepSeek API (`DEEPSEEK_API_KEY` from `~/.bashrc`, multi-provider extensible); Embedding/Reranker = Local RTX 5060 Ti FP16 (`BAAI/bge-m3` via native transformers + `sparse_linear.pt`; `BAAI/bge-reranker-v2-m3`; config-switchable to API/NoOp).
- Vector Store: Milvus Lite default (`data/vector_store/company_agent_milvus.db`, 4 collections = 12,263 hybrid vectors), hot-switchable to Docker Standalone via `MILVUS_URI=http://localhost:19530` (or local `.db` override via `COMPANY_AGENT_MILVUS_URI`).

## Completed Deliverables
- Phase 1 ETL & DuckDB Warehouse: `src/company_agent/etl/*`, `data/warehouse/company_agent.duckdb` (9 views, 8.99M recruitment + 500k financials + 74k addresses + 8 methodology docs).
- Phase 2 Models & Hybrid RAG: `src/company_agent/models/*`, `src/company_agent/rag/*`, `data/reports/phase2_retrieval_ablation.md` (R@1 60%->90%, MRR@5 0.740->0.9333).
- Phase 3 Enterprise Tools: `src/company_agent/tools/*` (EntityResolver, AST Python Sandbox, Analytics Tools, 949-col Schema-Aware Text-to-SQL w/ Self-Correction).
- Phase 4 LangGraph Orchestrator: `src/company_agent/agent/*` (5-node Plan-Execute-CRAG-Rewrite-Synthesize StateGraph + multi-turn `history` coreference inheritance + Token-level streaming + CJK CommonMark bold normalizer `markdown_utils.py`).
- Phase 5 Eval, API & Dual-Page UI: `src/company_agent/eval/benchmark.py`, `src/company_agent/api/server.py` (FastAPI SSE + `/api/company/{stock_code}/panorama`), `.streamlit/config.toml` (`shadcn-dual`), `app/streamlit_app.py` (`st.navigation`), `app/app_pages/chat.py` (ChatGPT-grade multi-turn & multi-chat UI), `app/app_pages/panorama.py` (5,979-company ECharts Panorama Dashboard), `data/reports/phase5_e2e_benchmark.md`, `README.md`.
- Full Beginner & Interview Knowledge Base: `knowledge/01_*.md` through `knowledge/05_phase5_eval_deployment_and_resume.md`.

## Verification & Launch Commands
```bash
HF_HUB_OFFLINE=1 uv run pytest -v
bash -ic 'HF_HUB_OFFLINE=1 uv run python scripts/run_phase5_eval.py'
HF_HUB_OFFLINE=1 uv run uvicorn company_agent.api.server:app --host 0.0.0.0 --port 8000
uv run streamlit run app/streamlit_app.py
```
