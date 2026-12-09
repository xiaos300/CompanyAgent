# PROJECT_STATUS.md — CompanyAgent 项目进度与计划总览

> 最后更新：2026-12-08

## 1. 当前总体状态
- **当前阶段**：**V1（Phase 1–5）+ V2 全量三阶段（Phase 6 持久化/并发 + Phase 7 可信 BYOD 防投毒 + Phase 8 Deep Research 多专家并行尽调与 HITL）已 100% 完成并全部验收通过！**
- **核心量化里程碑**：全仓 **39 项 `pytest` 零警告通过**；端到端三系统消融准确率 **62.5% → 100.0%**；Phase 7 10 组红队 **篡改检出率 100% / 注入拦截率 100% / 误报率 0%**；Phase 8 LangGraph `Send` 4 专家并行 + 反方风控 Critic **~27.8s** 产出 5,200+ 字带交互图表的自包含尽调报告。

## 2. 分阶段路线图与进度

| 阶段 | 核心目标 | 状态 | 核心交付物 |
| :--- | :--- | :---: | :--- |
| **Phase 1** | 数据清洗、广告/水印剥离、DuckDB 多源数仓、方法论知识库与工程文档底座 | **已验收通过** | `src/company_agent/etl/*`、`company_agent.duckdb`、`phase1_data_audit_report.md`、`knowledge/01_*.md`、`tests/test_phase1_etl.py`（9/9 passed） |
| **Phase 2** | 多提供商模型工厂 + 年报(Raw/Cleaned)与方法论/指标字典入库 + BGE-M3/Milvus Hybrid + Rerank + 首轮消融评测 | **已验收通过** | `src/company_agent/models/*`、`src/company_agent/rag/*`、`company_agent_milvus.db`、`phase2_retrieval_ablation.md`、`knowledge/02_*.md`、`tests/test_phase2_rag.py`（14/14 passed） |
| **Phase 3** | EntityResolver + AST 安全计算沙箱 + 高频招聘/空间分析工具 + 949 列宽表 Schema-Aware Text-to-SQL（含自纠错） | **已验收通过** | `src/company_agent/tools/*`、`scripts/demo_phase3_deepseek.py`（3/3 一次通过）、`knowledge/03_*.md`、`tests/test_phase3_tools.py`（19/19 passed） |
| **Phase 4** | LangGraph Agentic RAG 编排（Planner / Router / CRAG 反思重试 / AST 沙箱 / STAR-V 可溯源合成） | **已验收通过** | `src/company_agent/agent/*`、`scripts/demo_phase4_agent.py`（5 源多跳联调通过）、`knowledge/04_*.md`、`tests/test_phase4_agent.py`（22/22 passed） |
| **Phase 5** | 端到端 3 系统量化消融评测 + FastAPI SSE 后端 + Streamlit 双页工作台 + 简历/面试材料沉淀 | **已验收通过** | `src/company_agent/eval/*`、`src/company_agent/api/*`、`app/*`、`phase5_e2e_benchmark.md`、`knowledge/05_*.md`、`README.md` |
| **Phase 6** | V2 底座：SQLite WAL 会话/反馈/监控持久化 + 单卡 GPU 锁并发工具执行 + 串行 vs 并发实测压测 | **已验收通过** | `src/company_agent/storage/sqlite_store.py`、`scripts/benchmark_phase6_parallel.py`、`phase6_parallel_benchmark.md`、`knowledge/06_*.md`、`tests/test_phase6_storage_parallel.py` |
| **Phase 7** | V2 核心：可信 BYOD 动态 PDF 入库（PyMuPDF+pdfplumber 表格感知）+ DuckDB 跨源财务对账防投毒 + 间接提示词注入防御 + 10 题红队评测 | **已验收通过** | `src/company_agent/ingestion/*`、`app/app_pages/documents.py`、`phase7_security_redteam_report.md`、`knowledge/07_*.md`、`tests/test_phase7_byod_security.py` |
| **Phase 8** | V2 压轴：Deep Research 多专家并行尽调（LangGraph Send + HITL `interrupt()`）+ 反方矛盾审计 Critic + 自包含 HTML/MD 报告导出 | **已验收通过** | `src/company_agent/research/*`、`app/app_pages/research.py`、`phase8_deep_research_benchmark.md`、`knowledge/08_*.md`、`tests/test_phase8_deep_research.py` |

## 3. Phase 1 已完成资产核对清单
- [x] 选择性清理广告（2 个文件）与无关回归残留包（12 个 zip），完整保留版权声明与数据来源文件
- [x] 初始化 Python 3.11.18 + `uv` 环境与多提供商配置体系（`configs/settings.yaml`、`src/company_agent/config.py`）
- [x] 财务面板 ETL：`financials_annual`（95,486×949）、`financials_quarterly`（405,867×836）、`financial_metrics_dict`（950 条，808 条官方定义）
- [x] 空间地址 ETL：`company_addresses`（74,353 行，含 Haversine 注册-办公距离与分离标记）
- [x] 统一实体表：`company_master`（5,979 家公司）+ `company_aliases`（16,128 条历史/简称/全称别名）
- [x] 全量招聘批处理 ETL：2014–2026 共 **8,996,141 条**，剥离 **1,640,338 条**内嵌水印，标注 R&D/AI 岗位与有效月薪，产出公司级与行业级预聚合表
- [x] 统一 DuckDB 数仓注册与跨源审计报告（20 家年报企业跨 4 源 100% 对齐）
- [x] 方法论知识库整理（3 篇顶刊论文提取 + 5 份结构化企业决策框架）
- [x] 持久化工程规范与 `.agent_context/` AI 专用精简索引
- [x] Phase 1 核心代码中文教学注释补齐（L2 业务级）
- [x] Phase 1 小白向学习文档 `knowledge/01_phase1_data_foundation.md`
- [x] Phase 1 `pytest` 单元测试与验收（`tests/test_phase1_etl.py` 9/9 passed in 5.10s）

## 4. Phase 2 已完成资产核对清单
- [x] 多提供商模型工厂 `src/company_agent/models/`（DeepSeek 默认 LLM + 原生 `transformers` BGE-M3 Dense/Sparse + 本地 FP16 `bge-reranker-v2-m3` + API/NoOp 切换）
- [x] 5 步确定性年报轻度清洗器（全量 5,558 条数字 100% 零篡改、幂等）+ 方法论切片器（197 块）+ 950 财务指标描述器
- [x] Milvus Lite 4 大 Collection 全量 GPU 编码入库（12,263 条 Dense+Sparse 向量，耗时 192s）
- [x] 首轮 10 组受控消融评测报告（`phase2_retrieval_ablation.md`：Recall@1 由 60% 提升至 90%，Recall@3 达 100%，MRR@5 由 0.740 提升至 0.9333）
- [x] 小白向技术教程 `knowledge/02_phase2_models_and_hybrid_rag.md` 与 14/14 `pytest` 全量通过

## 5. Phase 3 已完成资产核对清单
- [x] `MILVUS_URI` / `MILVUS_TOKEN` 环境变量热切换支持（无缝切换 Milvus Lite 与 Docker Standalone）+ 话术沉淀至 `knowledge/02_*.md`
- [x] `src/company_agent/tools/entity_resolver.py`（5,979 家公司 + 16,128 别名内存极速解析 + 多公司文本抽取）
- [x] `src/company_agent/tools/python_sandbox.py`（受限 AST 白名单安全财务计算沙箱，拦截 RCE/逃逸/DoS）
- [x] `src/company_agent/tools/analytics_tools.py`（参数化 DuckDB 招聘趋势/行业基准、空间分离/集群、合并财务快照工具）
- [x] `src/company_agent/tools/sql_engine.py`（多指标子查询拆解 Schema Linking + 只读护栏 + DuckDB 报错 Self-Correction 闭环）
- [x] `tests/test_phase3_tools.py`（合并运行 19/19 passed，0 warnings）+ `scripts/demo_phase3_deepseek.py`（真实 DeepSeek API 3/3 一次执行通过）
- [x] 小白向教程 `knowledge/03_phase3_text2sql_and_tools.md` 与 `.agent_context/` 同步

## 6. Phase 4 已完成资产核对清单
- [x] 安装 `langgraph 1.2.25`、`langchain 1.5.2`、`fastapi 0.165.2`、`uvicorn 0.55.0`
- [x] `src/company_agent/agent/state.py`（`AgentState`、`ExecutionPlan`、`CRAGGrade`、`AgentResponse` 强类型契约）
- [x] `src/company_agent/agent/prompts.py`（Planner / CRAG Grader+Calc / STAR-V Synthesizer 中文受控提示词）
- [x] `src/company_agent/agent/graph.py`（5 节点 LangGraph StateGraph，含简单查找高分快通道、CRAG 条件重写回环防死循环、AST 沙箱确定性计算、`invoke()` 与 `stream_events()`）
- [x] `tests/test_phase4_agent.py`（合并全仓 22/22 passed，0 warnings）+ `scripts/demo_phase4_agent.py`（真实 DeepSeek 5 源多跳决策分析联调通过，6 项沙箱计算全中，19.17s 完成）
- [x] 小白向教程 `knowledge/04_phase4_langgraph_agentic_rag.md` 与 `.agent_context/` 同步

## 7. Phase 5 已完成资产核对清单
- [x] `data/eval/multi_source_benchmark.jsonl`（严格隔离的 6 题跨源多跳/财务计算/别名/空间评测集）
- [x] `src/company_agent/eval/benchmark.py` + `scripts/run_phase5_eval.py`（3 系统 × 16 题真实端到端消融评测，综合准确率 **62.5% → 100.0%**，跨源多跳 **0% → 100%**）
- [x] `src/company_agent/api/server.py`（FastAPI Lifespan 单例后端，`/health`、`/api/companies`、`/api/company/{stock_code}/panorama`、`/api/query`、`/api/stream` 节点+Token 双流 SSE + 多轮 `history` 上下文）
- [x] `src/company_agent/agent/markdown_utils.py`（代码安全中文 CommonMark 加粗规范化器，根治 `呈现**“北京+深圳”**` 渲染失效）
- [x] `app/streamlit_app.py` + `app/app_pages/chat.py` + `app/app_pages/panorama.py` + `.streamlit/config.toml`（Streamlit 1.68 `shadcn-dual` 双主题多页工作台：ChatGPT 级多轮连续对话工作台 + 全 A 股 5,979 家企业 ECharts 毫秒级全景看板）
- [x] `tests/test_phase5_api_eval.py` & `tests/test_phase4_agent.py`（含 Streamlit `AppTest` 多页验证、多轮代词继承、OOD 越界拒答护栏红队与 CJK Markdown 单测；全仓合并 **29/29 passed，0 warnings**）
- [x] `knowledge/05_phase5_eval_deployment_and_resume.md`（含可直接复制简历 STAR 话术 + 面试 10 连问）与终版 `README.md`

## 8. 后续可选进阶方向（V2 演进储备）
- 启动 Docker Milvus Standalone（`MILVUS_URI=http://localhost:19530`）配合 Attu 截图丰富 GitHub 展示；
- 将 `execute_tools` 升级为 `asyncio.gather` 异步并行执行进一步压降多跳延迟；
- 对年报复杂跨页财务表格引入版面/多模态解析器（MinerU / Docling）做增量消融对比。
