# CompanyAgent — 企业智能分析与商业决策辅助多源异构 Agentic RAG 系统

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-green.svg)](https://github.com/langchain-ai/langgraph)
[![DuckDB](https://img.shields.io/badge/Warehouse-DuckDB%20%2B%20Parquet-yellow.svg)](https://duckdb.org/)
[![Milvus](https://img.shields.io/badge/VectorDB-Milvus%20Lite%20%2F%20Standalone-00A1EA.svg)](https://milvus.io/)
[![Tests](https://img.shields.io/badge/Pytest-24%2F24%20Passed-brightgreen.svg)](./tests)

> 面向中国 A 股上市公司的**多源异构企业智能分析与商业决策辅助系统**。融合 **20 份完整年报长文本、50 万行 × 949 列财务超宽面板（1990–2025）、近 900 万条招聘微观大数据（2014–2026）、7.4 万条企业空间经纬度与经管顶刊方法论知识库**，基于 **LangGraph 5 节点状态机** 实现多步规划、Schema-Aware Text-to-SQL、BGE-M3 混合检索与精排、CRAG 自反思重试、AST 安全沙箱计算与强制可溯源决策报告生成。

---

## 1. 系统核心架构

```mermaid
flowchart TD
    UI["Streamlit 企业决策工作台 / REST 客户端"] -->|HTTP / SSE 实时节点流| API["FastAPI Lifespan 单例后端<br>/health · /api/companies · /api/query · /api/stream"]
    API --> LG

    subgraph LG["LangGraph 5 节点 Agentic RAG 状态机 (src/company_agent/agent/)"]
        N1["Node 1: understand_and_plan<br>EntityResolver 实体消歧 + DeepSeek JSON 规划"]
        N2["Node 2: execute_tools<br>多源异构工具按需调度"]
        N3["Node 3: grade_and_verify<br>CRAG 反思评估 + 高分快通道 + AST 安全计算沙箱"]
        N4["Node 4: rewrite_and_retry<br>证据不足 → 改写检索词二次补查 (防死循环)"]
        N5["Node 5: synthesize_report<br>跨源口径核验 + STAR-V 强制 Citation 决策报告"]
        N1 --> N2 --> N3
        N3 -->|insufficient & retry < max| N4 --> N3
        N3 -->|sufficient| N5
    end

    subgraph VectorEngine["非结构化语义引擎 — Milvus + 本地 GPU BGE-M3/Reranker"]
        V1["annual_reports_cleaned (5,558)<br>Dense + Sparse Hybrid(RRF) + Rerank"]
        V2["methodology_kb (197)<br>3篇顶刊实证论文 + 5份商业框架"]
        V3["financial_metrics_dict (950)<br>国泰安公式口径字典 → 动态选列"]
    end

    subgraph DataWarehouse["结构化冷热分层数仓 — DuckDB + ZSTD Parquet (3.56 GB)"]
        D1["financials_annual (95k × 949)<br>financials_quarterly (406k × 836)"]
        D2["recruitment_postings (8.99M)<br>recruitment_company_year (103k · 4ms)"]
        D3["company_addresses (74k · 经纬度)<br>company_master (5,979) / aliases (16k)"]
    end

    N2 --> VectorEngine
    N2 --> DataWarehouse
```

---

## 2. 核心技术亮点与真实量化评测

### 2.1 多源异构数据底座（Phase 1）
- **零 OOM 批处理 ETL**：在 7.3 GB 内存环境下，通过 `7zz` 对非固实 RAR5 按年单文件抽取 `.csv`（跳过 32.4 GB 冗余 `.dta`），DuckDB 限流 `2GB` 内存并开启磁盘溢写，将 12.6 GB 原始 CSV 压缩为 **3.56 GB ZSTD 分区 Parquet**。
- **深度数据清洗**：剥离 **1,640,338 条**招聘正文隐藏水印广告，修复股票代码浮点丢前导零（如 `27`→`000027`）与跨年 CSV 尾随空列，实现 20 家核心年报企业跨 4 大数据源 **20/20（100%）精准对齐**。
- **冷热分层实测查询耗时**：全量 899.6 万条招聘总数 **6.7 ms**，单公司明细扫描 **20.9 ms**，公司×年份预聚合热表 **4.0 ms**。

### 2.2 双阶段混合检索离线消融实验（Phase 2，`evaluation_seed.jsonl` 严格隔离）
| 实验配置（本地 RTX 5060 Ti FP16） | Recall@1 | Recall@3 | Recall@5 | MRR@5 | 平均耗时 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Global: Raw + Sparse | 20.00% | 60.00% | 70.00% | 0.3867 | 118.7 |
| Global: Cleaned + Sparse（5步清洗） | **40.00%** | 50.00% | 60.00% | **0.4700** | 82.8 |
| Filtered: Cleaned + Dense | 60.00% | 80.00% | 100.00% | 0.7400 | 17.1 |
| Filtered: Cleaned + Hybrid(RRF) | 50.00% | 70.00% | 90.00% | 0.6450 | 15.7 |
| **Filtered: Cleaned + Hybrid + Rerank** | **90.00%** | **100.00%** | **100.00%** | **0.9333** | **267.5** |

### 2.3 端到端三系统消融评测（Phase 5，DeepSeek 实测 16 题 × 3 系统 = 48 次）
| 系统架构 | Suite 1 年报事实查找 (10题) | Suite 2 跨源多跳/计算/MD&A (6题) | 综合准确率 | 引用溯源率 | 平均耗时 (s) | 平均 Token |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: |
| **A. Naive Dense RAG (Raw)** | 100.0% | 0.0% | **62.5%** | 100% | 1.13 | 2,043 |
| **B. Hybrid + Rerank RAG (Cleaned)** | 100.0% | 0.0% | **62.5%** | 100% | 1.60 | 2,279 |
| **C. CompanyAgent (LangGraph Agentic)** | **100.0%** | **100.0%** | **100.0%** | **100%** | **5.61** | **3,888** |

---

## 3. 快速开始

### 3.1 环境安装与配置
```bash
# 1. 同步 Python 3.11 依赖（含 PyTorch CUDA、Milvus Lite、LangGraph、FastAPI、Streamlit）
uv sync --extra rag --extra agent --extra dev

# 2. 配置密钥（推荐在 ~/.bashrc 导出 DEEPSEEK_API_KEY，或复制 .env.example 为 .env）
export DEEPSEEK_API_KEY="your_key_here"
```

### 3.2 运行数据管道与评测
```bash
# Phase 1: 多源流式 ETL 与 DuckDB 建仓（已幂等支持跳过）
uv run python scripts/run_phase1_etl.py --stage all

# Phase 2: BGE-M3 向量入库 Milvus Lite 与检索消融实验
HF_HUB_OFFLINE=1 uv run python scripts/run_phase2_index.py --stage all

# 运行全仓 29 项单元测试（零外部 API 依赖，含 SQL/AST 安全红队与 OOD 领域护栏测试）
HF_HUB_OFFLINE=1 uv run pytest -v

# Phase 5: 运行三系统端到端消融评测（调用 DeepSeek API）
HF_HUB_OFFLINE=1 uv run python scripts/run_phase5_eval.py
```

### 3.3 启动交互演示服务（双页产品工作台：智能决策对话 + 企业全景看板）
```bash
# 终端 1：启动 FastAPI SSE 后端（支持多轮 history、Token+Node 双流与全景看板 API）
HF_HUB_OFFLINE=1 uv run uvicorn company_agent.api.server:app --host 0.0.0.0 --port 8000

# 终端 2：启动 Streamlit 1.68 双页工作台（shadcn-dual 浅/深双主题）
uv run streamlit run app/streamlit_app.py
```

### 3.4 无缝切换至 Docker Milvus Standalone（生产并发模式）
基于统一 `MilvusClient` 抽象，无需修改业务代码，仅需设置环境变量 `MILVUS_URI` 即可从本地 Milvus Lite 切换至 Docker Milvus Standalone：
```bash
MILVUS_URI=http://localhost:19530 uv run python scripts/run_phase2_index.py --stage ingest
MILVUS_URI=http://localhost:19530 HF_HUB_OFFLINE=1 uv run uvicorn company_agent.api.server:app --port 8000
```

---

## 4. 项目导航与学习知识库

- **小白向分阶段深度教程（`knowledge/`）**：
  - [Phase 1：多源异构数据底座与防 OOM 批处理 ETL](knowledge/01_phase1_data_foundation.md)
  - [Phase 2：多提供商模型工厂、BGE-M3 混合检索与首轮消融](knowledge/02_phase2_models_and_hybrid_rag.md)
  - [Phase 3：949 列宽表 Schema-Aware Text-to-SQL 与安全计算沙箱](knowledge/03_phase3_text2sql_and_tools.md)
  - [Phase 4：LangGraph 状态机编排、CRAG 反思与多源决策合成](knowledge/04_phase4_langgraph_agentic_rag.md)
  - [Phase 5：端到端消融评测、FastAPI SSE 服务化与简历面试终极话术包](knowledge/05_phase5_eval_deployment_and_resume.md)
  - [Phase 6：SQLite WAL 持久化底座、线程安全并发工具与阿姆达尔定律实测](knowledge/06_phase6_persistence_and_parallel_agent.md)
  - [Phase 7：可信动态文档入库（BYOD）、跨源财务防投毒与反提示词注入](knowledge/07_phase7_byod_and_anti_poisoning.md)
  - [Phase 8：Deep Research 多专家并行尽调（LangGraph Send + HITL + 反方 Critic）](knowledge/08_phase8_deep_research_multi_agent.md)
- **工程规划与 AI 协作文档**：
  - [AGENTS.md](AGENTS.md) · [PROJECT_STATUS.md](PROJECT_STATUS.md) · [DECISIONS.md](DECISIONS.md) · [docs/development_log.md](docs/development_log.md)
  - AI 专用极简上下文索引（防爆 Token）：[.agent_context/HANDOFF_STATE.md](.agent_context/HANDOFF_STATE.md) · [.agent_context/REPO_MAP.yaml](.agent_context/REPO_MAP.yaml) · [.agent_context/DATA_SCHEMAS.yaml](.agent_context/DATA_SCHEMAS.yaml)
