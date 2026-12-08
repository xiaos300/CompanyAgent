# CompanyAgent — Phase 5 端到端三系统消融评测报告

- **评测模型**：DeepSeek (`deepseek-chat`) + 本地 RTX 5060 Ti FP16 (`BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3`)
- **评测集（严格隔离未入库）**：Suite 1 年报事实题（10 题）+ Suite 2 跨源多跳/财务计算/别名/空间题（6 题），共 16 题

## 1. 端到端核心指标对比

| 系统架构 | Suite 1 年报查找准确率 | Suite 2 跨源多跳/计算准确率 | 综合准确率 | 引用溯源率 (Suite 1/2) | 平均耗时 (s) | 平均 Token |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: |
| **A. Naive Dense RAG (Raw)** | 100.0% | 0.0% | **62.5%** | 100% / 100% | 1.13 | 2,043 |
| **B. Hybrid + Rerank RAG (Cleaned)** | 100.0% | 0.0% | **62.5%** | 100% / 100% | 1.60 | 2,279 |
| **C. CompanyAgent (LangGraph Agentic RAG)** | 100.0% | 100.0% | **100.0%** | 100% / 100% | 5.61 | 3,888 |

## 2. Suite 2（跨源多跳与计算）逐题胜负明细

| 题号 | 考察能力 | Naive Dense RAG | Hybrid+Rerank RAG | **CompanyAgent (Agentic)** |
| :--- | :--- | :---: | :---: | :---: |
| `ms_01` | financial_cagr | ❌ | ❌ | **✅** |
| `ms_02` | financial_ratio | ❌ | ❌ | **✅** |
| `ms_03` | alias_recruitment | ❌ | ❌ | **✅** |
| `ms_04` | spatial_separation | ❌ | ❌ | **✅** |
| `ms_05` | multi_source_decision | ❌ | ❌ | **✅** |
| `ms_06` | annual_report_mda | ❌ | ❌ | **✅** |
