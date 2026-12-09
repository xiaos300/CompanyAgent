# Development Log — 开发过程与变更记录

## 2026-12-07 — Phase 1：数据底座构建、脏数据清洗与工程规范初始化

### 变更文件清单
- **项目配置与环境**：
  - 新增 `pyproject.toml`、`.gitignore`、`.env.example`、`configs/settings.yaml`、`README.md`
  - 新增 `src/company_agent/__init__.py`、`src/company_agent/config.py`
  - 安装 `.venv/bin/7zz`（7-Zip 26.00 官方 Linux x64 静态二进制）用于 RAR5 非固实单文件按需提取
- **ETL 与数据仓库模块**：
  - 新增 `src/company_agent/etl/financials.py`（年度/季度宽表流式转 Parquet + 合并 18 份 `[DES]` 与 `字段说明.txt` 构建 950 指标字典）
  - 新增 `src/company_agent/etl/addresses.py`（`openpyxl read_only` 流式解析 + Haversine 空间距离与总部办公分离特征）
  - 新增 `src/company_agent/etl/company_master.py`（跨源 5,979 家公司主表与 16,128 条别名映射）
  - 新增 `src/company_agent/etl/recruitment.py`（2014–2026 分年解压清洗、剥离 164 万条水印、R&D/AI 岗位标注、公司/行业双预聚合）
  - 新增 `src/company_agent/etl/warehouse.py`（注册 9 张统一 DuckDB 视图）
  - 新增 `src/company_agent/etl/methodology.py`（整理 3 篇顶刊论文与 5 份分析框架，生成 `manifest.jsonl`）
  - 新增 `src/company_agent/etl/audit.py`（跨源对齐与质量审计报告生成）
  - 新增 `scripts/run_phase1_etl.py`（支持分阶段、分年份断点续跑的 CLI 入口）
- **方法论语料与工程规范**：
  - 新增 `data/knowledge/methodology/frameworks/01~05_*.md`（5 份企业智能分析与商业决策方法论框架）
  - 新增 `AGENTS.md`、`.agents/rules/comment-standards.md`、`DECISIONS.md`、`PROJECT_STATUS.md`、`docs/development_log.md`
  - 新增 `.agent_context/REPO_MAP.yaml`、`.agent_context/DATA_SCHEMAS.yaml`、`.agent_context/HANDOFF_STATE.md`
- **数据清理（保留版权与来源）**：
  - 删除 `dataset/上市公司招聘大数据/参考文献/00.新人首单免费打印可顺丰包邮 VX扫码.jpg`
  - 删除 `dataset/上市公司招聘大数据/参考文献/马克数据汇总（2026年2月28日更新）.pdf`
  - 删除 `dataset/上市公司指标大数据/原始数据/年度/empirical-*.zip`（12 份无关回归产物）

### 关键踩坑与工程解决方案
1. **WSL 内存仅 7.3 GB，原始招聘包解压后超 42 GB**：
   - 原因：`分年份保存数据.rar`（RAR5 非固实归档）同时打包了 9.85 GB `.csv` 和 32.4 GB 冗余 `.dta`。
   - 解决：利用非固实 RAR5 支持随机寻址的特性，通过 `7zz e` **每次仅解压单个年份的 `.csv`**，DuckDB 设置 `memory_limit='2GB'`、`preserve_insertion_order=false` 与磁盘溢写目录，流式写出 ZSTD Parquet 后立即删除临时 CSV。全程耗时 58.8 秒，零 OOM。
2. **宿主机无 C 编译器导致 `unrar-cffi` 编译失败**：
   - 解决：放弃源码编译，直接将官方静态单文件二进制 `7zz` 放入 `.venv/bin/7zz`，零 root 权限原生支持 RAR5。
3. **跨年招聘 CSV Schema 不一致与脏数据**：
   - 2019/2024/2025 年 CSV 末尾多出一个无名空逗号列（24 列 vs 23 列）→ 动态读取首行表头构造显式 `columns={...}` 映射；
   - 股票代码出现 `1.0`、`27` 等浮点/去零格式 → 正则去 `.0` 并 `LPAD(..., 6, '0')`；
   - `职位描述` 末尾混入 1,640,338 条 `来源：马 克 数 据 网` / `（来自 马克数据网）` 隐蔽水印 → 正则统一剥离；
   - 月薪混入小时工（如 14 元）与疑似年薪（如 80000 元大专岗）→ 保留原始值并增加 `is_valid_monthly_salary` 与 `monthly_salary_mid` 过滤标记。
4. **DuckDB 2.0 `read_csv` 参数变更**：
   - 报错：`Invalid named parameter "allow_quoted_newlines"`。
   - 解决：DuckDB 2.0 原生在指定 `quote='"'` 时自动处理引号内换行，移除废弃参数即可通过。

### 实测验证结果
- 财务面板 ETL：57.71s（年度 95,486 行 306.5 MB，季度 405,867 行 945.7 MB，指标字典 950 条）
- 空间地址 ETL：2.43s（74,353 行，1.78 MB）
- 公司主表 ETL：0.21s（5,979 家公司，16,128 条别名）
- 招聘全量 ETL：58.82s（8,996,141 条，2.30 GB Parquet；单公司明细查询实测 20.9 ms，预聚合表查询 4.0 ms）
- 跨源对齐审计：20 家核心年报企业与财务、地址、招聘库 **20/20（100%）重合**。
- 单元测试验收：`uv run pytest -v` 运行 `tests/test_phase1_etl.py` **9/9 全部通过（5.10s）**，验证了 9 张 DuckDB 视图、6 位股票代码补零、164 万条水印零残留、月薪口径约束、Haversine 精度、广告清除/版权保留与方法论 manifest 完整性。
- 知识库沉淀：已撰写 [knowledge/01_phase1_data_foundation.md](../knowledge/01_phase1_data_foundation.md)（面向初学者详解冷热分层、DuckDB/Parquet/RAR5 原理、7 阶段数据流、6 大数据坑与 3 道面试高分问答）。

---

## 2026-12-07 — Phase 2：多提供商模型工厂、Milvus Lite 混合向量库与首轮消融评测

### 变更文件清单
- **依赖与配置更新**：
  - 更新 `pyproject.toml`（`rag` 组引入 `pymilvus[milvus-lite]`、`torch 2.15+cu132`、`transformers 5.26`、`huggingface-hub`、`numpy`、`rank-bm25`、`jieba`；新增 `agent` 组）
  - 更新 `configs/settings.yaml`、`src/company_agent/config.py`（新增 `MilvusConfig` 四大 Collection 配置）、`DECISIONS.md`（锁定 `DEC-005`）
- **模型工厂模块 (`src/company_agent/models/`)**：
  - `llm.py`：多提供商 OpenAI-Compatible `LLMClient`（默认直读 `~/.bashrc` 的 `DEEPSEEK_API_KEY`，支持同步/流式与 Reasoner）
  - `embedder.py`：原生 `transformers` + 官方 `sparse_linear.pt` 实现 `BGEM3LocalEmbedder`（RTX 5060 Ti FP16，Dense 1024 + Sparse 词法权重，零 `FlagEmbedding` 冲突）+ `APIEmbedder` 切换
  - `reranker.py`：`LocalCrossEncoderReranker`（`bge-reranker-v2-m3` FP16 + Sigmoid）+ `APIReranker` + `NoOpReranker`
- **RAG 入库、检索与评测模块 (`src/company_agent/rag/`)**：
  - `cleaner.py`：5 步幂等年报轻度清洗器（全量 5,558 条数字零篡改）+ 方法论滑动窗口切片器（197 块）+ 950 指标描述构造器
  - `milvus_store.py`：Milvus Lite 4 Collection 管理 + Dense/Sparse/Hybrid(RRF) 检索 + UTF-8 字节安全截断
  - `retriever.py`：二阶段 `HybridRetriever`（Recall@20 → Cross-Encoder Top-5 + 标量过滤）
  - `ingest.py`、`eval_retrieval.py`、`scripts/run_phase2_index.py`、`tests/test_phase2_rag.py`
- **知识沉淀与 AI 索引同步**：
  - 新增 [knowledge/02_phase2_models_and_hybrid_rag.md](../knowledge/02_phase2_models_and_hybrid_rag.md)
  - 同步更新 `PROJECT_STATUS.md`、`.agent_context/REPO_MAP.yaml`、`.agent_context/DATA_SCHEMAS.yaml`、`.agent_context/HANDOFF_STATE.md`

### 关键踩坑与解决方案
1. **Milvus Lite 3.2 跨进程重连 `released` 状态异常（code=101）**：在 `MilvusStore` 中新增 `_loaded_collections` 集合与自动 `ensure_loaded()`。
2. **`pymilvus 3.0.4` 主键返回字段名破坏性变更**：`search()` 返回字典主键名从 2.x 固定 `"id"` 改为实际主键名（`"chunk_id"` / `"metric_id"`），已做双版本兼容解析并在单测中强断言防护。
3. **`transformers 5.x` 废弃 `torch_dtype`**：改为 `dtype=...` 实现零警告加载。

### 实测验证结果
- **GPU 全量入库（RTX 5060 Ti FP16）**：4 张 Collection 共 **12,263 条** Dense+Sparse 混合向量总耗时 **192.38s**（`annual_reports_raw` 5,558 / `annual_reports_cleaned` 5,558 / `methodology_kb` 197 / `financial_metrics_dict` 950）。
- **首轮 10 组消融实验（`evaluation_seed.jsonl` 严格隔离）**：
  - 轻度清洗使 `Sparse` Recall@1 翻倍（**20% → 40%**），MRR@5 从 **0.3867 → 0.4700**；
  - `Cleaned + Hybrid(RRF) + Cross-Encoder Rerank` 使 **Recall@1 从 60% → 90%（+30 pp）**、**Recall@3 达 100%**、**MRR@5 从 0.7400 → 0.9333（+26.1%）**，带公司过滤平均耗时 **267.5 ms**。
- **单元测试验收**：`HF_HUB_OFFLINE=1 uv run pytest -v` **14/14 全部通过（28.55s）**。

---

## 2026-12-07 — Phase 3：企业实体消歧、AST 安全计算沙箱与 949 列宽表 Schema-Aware Text-to-SQL

### 变更文件清单
- **Milvus 热切换补齐**：
  - 更新 `src/company_agent/config.py`、`src/company_agent/rag/milvus_store.py`、`.env.example`（新增 `MILVUS_URI` / `MILVUS_TOKEN` 环境变量覆盖，支持无缝切换 Lite 与 Docker Standalone），并将对应架构权衡与简历话术写入 `knowledge/02_phase2_models_and_hybrid_rag.md`
- **企业工具层 (`src/company_agent/tools/`)**：
  - 新增 `entity_resolver.py`（5,979 家公司与 16,128 别名内存索引，支持历史曾用名如“深发展A”→`000001` 与自由文本多公司抽取）
  - 新增 `python_sandbox.py`（AST 白名单递归求值器，内置 `yoy_growth`/`cagr`/`dupont_roe`/`ratio_pct`/`percentile_rank`，封杀属性链逃逸与大指数 DoS）
  - 新增 `analytics_tools.py`（只读参数化 DuckDB 工具：招聘趋势与同行业对标、空间分离与同省产业集群、合并财务快照）
  - 新增 `sql_engine.py`（多指标子查询拆解 Schema Linking + 只读 SQL 护栏 + DuckDB 报错 Self-Correction 重试闭环）
  - 新增 `scripts/demo_phase3_deepseek.py`、`tests/test_phase3_tools.py`
- **知识沉淀与索引同步**：
  - 新增 [knowledge/03_phase3_text2sql_and_tools.md](../knowledge/03_phase3_text2sql_and_tools.md)
  - 同步更新 `PROJECT_STATUS.md`、`.agent_context/REPO_MAP.yaml`、`.agent_context/HANDOFF_STATE.md`

### 实测验证结果
- **离线单元测试**：`HF_HUB_OFFLINE=1 uv run pytest -v` → **19/19 全部通过，0 warnings（51.21s）**（含红队注入拦截、多指标 Schema Linking 同时召回 ROE+流动比率、Mock 自纠错重试闭环）。
- **真实 DeepSeek API 联调**（`scripts/demo_phase3_deepseek.py`）：
  1. 949 列财务宽表 5 指标查询（中科创达 2019–2024）：`success=True, attempts=1, rows=6`
  2. 多公司招聘对比（中科创达 vs 同花顺 2019–2024，自动写出加权平均月薪 CTE）：`success=True, attempts=1, rows=12, 2.21s`
  3. 广东省总部-办公分离最远 Top-5（华铁股份/神州数码/中信证券等）：`success=True, attempts=1, rows=5, 2.51s`

---

## 2026-12-07 — Phase 4：LangGraph 5 节点 Agentic RAG 状态机与 5 源多跳商业决策联调

### 变更文件清单
- **依赖安装**：同步 `agent` 依赖组（`langgraph 1.2.25`、`langchain 1.5.2`、`fastapi 0.165.2`、`uvicorn 0.55.0`）
- **Agent 编排核心 (`src/company_agent/agent/`)**：
  - 新增 `state.py`（`AgentState`、`ExecutionPlan`、`CalcSpec`、`CRAGGrade`、`AgentResponse`）
  - 新增 `prompts.py`（Planner JSON / CRAG Grader + 沙箱计算抽取 / STAR-V 商业决策合成提示词）
  - 新增 `graph.py`（5 节点 LangGraph StateGraph，支持高分简单查找快通道、条件边 CRAG 改写补查防死循环、AST 沙箱确定性计算、`invoke()` 与 `stream_events()` 节点级事件流）
  - 新增 `scripts/demo_phase4_agent.py`、`tests/test_phase4_agent.py`
- **知识沉淀与索引同步**：
  - 新增 [knowledge/04_phase4_langgraph_agentic_rag.md](../knowledge/04_phase4_langgraph_agentic_rag.md)
  - 同步更新 `PROJECT_STATUS.md`、`.agent_context/REPO_MAP.yaml`、`.agent_context/HANDOFF_STATE.md`

### 实测验证结果
- **离线全量单测**：`HF_HUB_OFFLINE=1 uv run pytest -v` → **22/22 全部通过，0 warnings（58.53s）**（验证快通道、CRAG 条件回环重试 + AST 沙箱精确计算 `15.37%`、节点流式输出）。
- **真实 DeepSeek 端到端联调**（`data/reports/phase4_live_agent_demo.json`）：
  1. 江化微 2019 客户集中度查找：`simple_lookup` 单工具命中 PDF 第 18 页（41.47%，20,331.43 万元）并交叉核验 PDF 第 16 页营收，耗时 **8.24s**；
  2. 中科创达 5 源深度商业决策分析：一次性联动方法论库 + 2019 年报 + 949 列财务 SQL + 900 万招聘库 + 空间布局库 + **6 项 Python AST 沙箱计算（2019–2024 营收 CAGR = `24.13%`、研发费用率 `15.37% → 19.09%`、净利率 `12.98% → 7.48%`）**，输出全溯源 STAR-V 决策报告，全程仅 **19.17s**。

---

## 2026-12-07 — Phase 5（项目收官）：三系统端到端消融评测、FastAPI SSE 服务化、Streamlit 演示前端与简历话术包

### 变更文件清单
- **依赖更新**：`pyproject.toml` `agent` 组引入 `streamlit 1.68.0`
- **端到端评测 (`src/company_agent/eval/`)**：
  - 新增严格隔离评测集 `data/eval/multi_source_benchmark.jsonl`（6 题跨多年财务 CAGR、比率、历史曾用名+招聘、空间分离与 5 源深度决策）
  - 新增 `benchmark.py`、`scripts/run_phase5_eval.py`，产出 `data/reports/phase5_e2e_benchmark.md` / `.json`
- **服务化与演示前端**：
  - 新增 `src/company_agent/api/server.py`（FastAPI Lifespan 单例托管 + `/health`、`/api/companies`、`/api/query`、`/api/stream` SSE 实时节点流 + 依赖注入可测性）
  - 新增 `app/streamlit_app.py`（Streamlit 企业智能分析工作台，含预置 5 大场景、SSE 节点实时进度条、SQL/沙箱/Citation 面板与侧边栏别名快查）
  - 新增 `tests/test_phase5_api_eval.py`
- **终版文档与知识沉淀**：
  - 新增 [knowledge/05_phase5_eval_deployment_and_resume.md](../knowledge/05_phase5_eval_deployment_and_resume.md)（含可直接复制简历的 STAR 量化话术 + 面试 10 连问）
  - 全面升级 [README.md](../README.md)（架构 Mermaid 图、Phase 1–5 实测指标表、一键启动与 Milvus Lite ↔ Standalone 切换命令）
  - 同步收口 `PROJECT_STATUS.md`、`.agent_context/REPO_MAP.yaml`、`.agent_context/HANDOFF_STATE.md`

### 实测验证结果
- **全仓单元测试**：`HF_HUB_OFFLINE=1 uv run pytest -v` → **24/24 全部通过，0 warnings（55.87s）**。
- **真实 DeepSeek 三系统端到端消融评测（16 题 × 3 系统 = 48 次，耗时 2m40s）**：
  - System A（Naive Dense RAG）：Suite 1 `100%` / Suite 2 `0%` / 综合 **`62.5%`**（1.13s，2,043 tok）
  - System B（Hybrid + Rerank RAG）：Suite 1 `100%` / Suite 2 `0%` / 综合 **`62.5%`**（1.60s，2,279 tok）
  - System C（CompanyAgent LangGraph Agentic RAG）：Suite 1 `100%` / Suite 2 **`100%`** / 综合 **`100.0%`**，引用溯源率 **`100%`**（5.61s，3,888 tok）

---

## 2026-12-07 | Phase 5.5：产品级双页交互工作台（多轮对话 + 企业全景看板）与中文 Markdown 渲染根治

### 问题诊断与升级动机
初版 Phase 5 Streamlit 界面采用单次表单 + 按钮模式（类似测试台），存在三大产品体验短板：
1. 无多轮上下文记忆与多会话切换（第二轮追问“它的研发投入如何？”无法继承实体）；
2. SSE 仅推节点完成事件，最终报告整段弹出，无打字机流式体验；
3. 中文字符紧贴中文标点与 `**`（如 `呈现**“北京+深圳”双核布局**`）触发 CommonMark 规范的 left-flanking delimiter 边界判定缺陷，导致前端展示原始 `**` 符号。

### 本次修改
- **后端多轮记忆、真 Token 流式与全景看板 API**：
  - 新增 `src/company_agent/agent/markdown_utils.py`：`normalize_cjk_markdown()` 在严格跳过代码块与行内代码的前提下，自动在 `CJK + ** + 标点` 边界补充外侧空格，根治前端加粗渲染失效；
  - 更新 `src/company_agent/agent/state.py` 与 `src/company_agent/agent/graph.py`：引入 `chat_history`、Node 1 历史对话实体代词继承、Node 5 真 Token-by-Token 流式输出（`event: "token"`）及结构化 3 条追问建议生成；
  - 更新 `src/company_agent/api/server.py`：新增 `ChatTurn` / `history` 参数与零 LLM 消耗的 `GET /api/company/{stock_code}/panorama`（毫秒级聚合 DuckDB 财务 + 招聘 + 行业基准 + 空间生态）；
  - 更新 `src/company_agent/config.py`：新增 `COMPANY_AGENT_MILVUS_URI` 优先环境变量，避免本地 `.db` 覆盖与 `pymilvus` 内置 `MILVUS_URI` 校验冲突。
- **前端 Streamlit 1.68 现代双页工作台**：
  - 新增 `.streamlit/config.toml`（官方 `shadcn-dual` 浅/深双主题 + 侧边栏独立对比色 + `gatherUsageStats = false`）；
  - 新增 `app/ui_client.py`、重构 `app/streamlit_app.py`（`st.navigation` + `st.Page` 顶栏多页路由）；
  - 新增 `app/app_pages/chat.py`（多轮连续对话、侧边栏新建/切换历史会话、`st.chat_input(submit_mode="stop")`、`:shimmer[...]` + 嵌套 `type="step"` 推理时间轴、打字机流式正文、SQL/AST/Citation 折叠抽屉、`st.feedback("thumbs")`、底部追问胶囊与中断重试）；
  - 新增 `app/app_pages/panorama.py`（全 A 股 5,979 家企业毫秒级全景看板：4 等宽 KPI 卡片、3 张 Apache ECharts 交互图表、区域产业集群与财务明细表、一键携带 Prompt 跳转深度对话）。

### 踩坑复盘与实测验证
- **踩坑**：`pymilvus` 导入时会自动读取环境变量 `MILVUS_URI` 并强制校验其为 `http(s)://`，若传入本地 `.db` 路径会直接抛 `ConnectionConfigException`。已通过引入 `COMPANY_AGENT_MILVUS_URI` 彻底规避。
- **全仓单元测试**：`HF_HUB_OFFLINE=1 COMPANY_AGENT_MILVUS_URI=<tmp_snapshot> uv run pytest -v` → **27/27 全部通过，0 warnings（40.68s）**，新增覆盖 CJK Markdown 规范化、多轮实体继承、Token+Node 双流 SSE、全景看板 API 与 Streamlit `AppTest` 双页渲染。
- **无障碍与运行验证**：通过 Streamlit 1.68 Agent API 无头启动检查（`gatherUsageStats = false` 后零告警），所有 `st.echarts_chart` 与 `st.dataframe` 均配备语义 `alt` 属性，零 `use_container_width` 废弃参数与零自定义 CSS Hack。

---

## 2026-12-07 | Phase 5.6：领域边界护栏（Domain Guardrail）与越界请求短路机制

### 红队暴露的真实缺陷
用户实测输入领域外问题“帮我用python写一个冒泡排序”时，系统竟输出了完整的冒泡排序代码且顶部误标“已完成多源推理”。
**根因拆解**：
1. `ExecutionPlan.query_type` 缺少 `out_of_domain` / `capability_intro` 意图分支；
2. `understand_and_plan` 后无条件流转至 `execute_tools → grade_and_verify → synthesize_report`，导致 0 工具命中的越界问题直接带着空证据包进入 Synthesizer，被 DeepSeek 通用基座能力顺手解答。

### 三重纵深防御修复
- **Layer 1（Planner 最高优先级护栏）**：在 `state.py` 扩展 `out_of_domain` 与 `capability_intro`，在 `prompts.py` 增设第 0 步领域判定（即便多轮历史曾出现公司名，当前句属通用编程/闲聊/无关问题也强制判为 `out_of_domain`）。
- **Layer 2（结构性双锁 + LangGraph 短路节点）**：在 `graph.py` 的 Node 1 增加零工具兜底锁（`active_tools == []` 强制降级 `out_of_domain` 并清空历史继承实体）；新增 `_route_after_plan` 条件边与确定性 `_node_guardrail_response` 节点，越界与问候类问题在 Node 1 后直接短路返回确定性引导文案（零工具查询、零 Synthesizer LLM 调用、同步覆盖 `invoke()` 与 `stream_events()`），并在 `ui_client.py` / `chat.py` 精准展示“已触发领域边界护栏”。
- **Layer 3（Synthesizer 纵深兜底）**：在 `SYNTHESIZER_SYSTEM_PROMPT` 新增铁律 0，严禁自由编写通用代码或回答领域外问题。

### 实测验证结果
- **全仓自动化测试**：`HF_HUB_OFFLINE=1 COMPANY_AGENT_MILVUS_URI=<tmp_snapshot> uv run pytest -v` → **29/29 全部通过，0 warnings（47.39s）**，新增 `test_agent_out_of_domain_guardrail_blocks_general_coding`（含模拟 Planner 漏判验证双锁）与 `test_agent_capability_intro_short_circuit`。
- **真实 DeepSeek API 4 场景实测**：
  - 单轮“帮我用python写一个冒泡排序” → `out_of_domain`, `tools=[]`（1.20s 拦截）；
  - 多轮带中科创达上下文追问“帮我用python写一个冒泡排序” → `out_of_domain`, `tools=[]`（0.99s 拦截）；
  - “你好，你能做什么？” → `capability_intro`, `tools=[]`（0.89s 快速引导）；
  - “中科创达2019年营业收入和研发费用分别是多少？” → `financial_analysis`, `tools=['sql']`（1.15s 正常放行，零误杀）。

---

## 2026-12-08 | UI 体验打磨：URL 自愈、CCv2 一键复制按钮、侧边栏对齐与研报级角标溯源

### 本次打磨项
- **后端地址自愈与防代理干扰**（`app/ui_client.py`、`app/streamlit_app.py`、`app/app_pages/{chat,panorama}.py`）：新增 `normalize_api_base()`（空值回退默认、自动补全 `http://`、本机回环禁用系统代理）与 `persist_state="session"`，杜绝 `Request URL is missing an 'http://' or 'https://' protocol.`。
- **CCv2 一键复制按钮**（`app/ui_client.py`、`app/app_pages/chat.py`）：基于 `st.components.v2.component()` 实现适配浅/深双主题的剪贴板复制图标，位于点赞/踩右侧，零 rerun 静默复制并反馈绿色“✓ 已复制”。
- **侧边栏最近对话排版修复**（`app/app_pages/chat.py`）：移除 tertiary 按钮多余的 `width="stretch"` 解决短标题居中漂浮，加入会话状态图标与右侧删除按钮。
- **研报级角标溯源升级**（`markdown_utils.py`、`prompts.py`、`graph.py`、`benchmark.py`、`chat.py`）：将底层 `DuckDB recruitment_company_year` / 冗长公式括号升级为“正文极简数字角标 `[1][2]` + 文末业务可读 `### 参考来源` + 底部美化溯源抽屉”，实现业务阅读与技术审计分层展示；同步消除空维度英文开发键名与 `[来源: 证据包 ... 为空]` 泄漏。
- **对话内嵌交互式 ChatBI 数据工作台**（`sql_engine.py`、`graph.py`、`prompts.py`、`app/chatbi_explorer.py`、`app/app_pages/chat.py`）：
  - **LLM 上下文与前端全量解耦**：SQL 默认上限提至 500 行，Node 2 在内存中按 6 位代码规则与 `company_master` 自动补全 `股别`（A/B股）、`上市板块`（沪/深主板、创业板、科创板、北交所、B股）与 `在市状态`（正常在市/ST警示/历史退市转板），正文 Prompt 仅送前 20 条样例省 80%+ Token，全量数据直通前端；
  - **独立 `@st.fragment` 零 LLM 交互筛选**：任意返回 ≥2 行 SQL 数据的回答下方自动挂载「展开全量交互清单」与「导出全量 CSV（UTF-8-SIG Excel 零乱码）」操作条，展开后支持关键词搜索、股别/板块/在市状态多选胶囊、行业多选、年份滑块、实时联动 ECharts 分布图（板块/行业 Top 10）及表内 `ButtonColumn` 行级一键下钻（跳转全景看板 / 当前对话深度分析）。

### 实测验证结果
- `tests/test_phase5_api_eval.py`：**4/4 passed**（覆盖 URL 规范化、研报编号来源美化、内部来源泄漏过滤、ChatBI 全量交互清单展开+ECharts+ButtonColumn、CCv2 复制组件与侧边栏多会话渲染）；
- `tests/test_phase3_tools.py` & `tests/test_phase4_agent.py`：**11/11 passed**（0 warnings）；
- Streamlit Agent API 无头实测：`status: "ready"`，控制台零告警。

---

## 2026-12-08 | Phase 6：SQLite WAL 持久化底座、线程安全多源工具并发与反馈闭环

### 核心修改
- **决策锁定**：更新 `DECISIONS.md`（DEC-009），锁定 V2 面向大模型 Agent 算法岗的 `Phase 6 → 7 → 8` 演进路线。
- **SQLite WAL 统一持久化存储**（`src/company_agent/storage/sqlite_store.py`）：
  - 构建 `conversations`、`messages`、`feedback_logs`（按 `msg_id` 幂等 UPSERT）与 `query_traces` 四张表，启用 WAL + 外键级联 + 写锁防 `database is locked`。
- **线程安全真并发工具执行**（`src/company_agent/rag/retriever.py`、`src/company_agent/agent/graph.py`）：
  - 在 `HybridRetriever` 为单卡 RTX 5060 Ti 本地 `embedder.encode` 与 `reranker.rerank` 加上细粒度 `_gpu_lock`，防止并发 CUDA 流竞争与显存峰值溢出；
  - 将 Node 2 `_node_execute_tools` 升级为 `ThreadPoolExecutor` 真并发 + 固定规范顺序确定性归并，暴露 `parallel_tools` 开关并在 Trace 记录 `per_tool_ms` / `sum_tool_ms`。
- **FastAPI & Streamlit 全链路接线**（`src/company_agent/api/server.py`、`app/ui_client.py`、`app/app_pages/chat.py`）：
  - 新增 `/api/chats`、`/api/chats/{chat_id}`、`/api/chats/{chat_id}/messages`、`DELETE /api/chats/{chat_id}`、`/api/feedback` 与 `/api/observability/summary`；
  - 前端支持刷新/重启自动惰性恢复历史会话与点赞状态、删除同步落库、侧边栏新增「运行监控与反馈闭环」面板（按需展开查询）。
- **知识沉淀**：新增 [knowledge/06_phase6_persistence_and_parallel_agent.md](../knowledge/06_phase6_persistence_and_parallel_agent.md)。

### 实测验证结果
- **自动化测试**：
  - `tests/test_phase5_api_eval.py` + `tests/test_phase6_storage_parallel.py`：**7/7 passed（2.68s，0 warnings）**，可控 5 工具并发实测输出 100% 一致且加速 >2x；
  - `tests/test_phase4_agent.py`：**6/6 passed（29.54s，0 warnings）**（真实本地 GPU + Milvus + DuckDB 并发回归）；
  - Streamlit Agent API 无头实测：`status: "ready"`，零告警。
- **真实 DeepSeek + GPU + DuckDB 串行 vs 并发压测**（`data/reports/phase6_parallel_benchmark.md`）：
  - `Q1_5source_deep`（5 源全开）：串行 Node 2 `4,573.4 ms` → 并发 **`3,432.2 ms`**（**-25.0%、1.33x**，端到端 `20.21s → 18.15s`），精准验证阿姆达尔定律下 Text-to-SQL 云端 HTTP 为主要木桶长板。

---

## 2026-12-08 | Phase 7：可信动态 PDF 入库（BYOD）、跨源财务防投毒与反提示词注入

### 核心修改
- **依赖与隔离配置**：安装 `pymupdf`（采用新 API `import pymupdf` 零告警）；在 `settings.yaml`、`config.py` 与 `milvus_store.py` 新增物理隔离 Collection `user_uploaded_docs` 及 `delete_by_doc_id()`，在 `sqlite_store.py` 新增 `uploaded_documents` 表，`.gitignore` 排除 `data/uploads/`。
- **Phase 7 核心算法与安全引擎**（`src/company_agent/ingestion/`）：
  - `pdf_parser.py`：`PyMuPDF + pdfplumber` 表格感知 + 跨页货币单位/章节上下文继承解析器（附 `pypdf` 消融基线）；
  - `security_guard.py`：间接提示词注入扫描与原地脱敏（含 `\u200b` 零宽字符剥离）+ `<untrusted_user_document>` XML 数据/指令边界封装；
  - `reconciler.py`：依托本地 DuckDB 949 列 `financials_annual` 合并报表的跨源财务锚点自动对账门禁，四级裁决（`verified_consistent` / `minor_diff` / `conflict_suspected` / `unverified_new_period`）与盈亏符号反转检测；
  - `pipeline.py`：`TrustedDocumentPipeline`（30MB/PDF 魔数校验、SHA-256 幂等去重、小批次单卡 GPU 锁入库隔离库、一键彻底删除）。
- **Agent、API 与前端 Page 3 接线**：
  - `retriever.py`、`state.py`、`prompts.py`、`graph.py`：新增 `search_user_docs()`、`active_doc_ids` 并行检索、XML 隔离注入与 Synthesizer 铁律 6（高危冲突严禁采信被篡改数字并醒目预警）；
  - `server.py`：新增 `POST /api/documents/upload`、`GET /api/documents`、`GET /api/documents/{doc_id}`、`DELETE /api/documents/{doc_id}`；
  - 新增 Page 3 `app/app_pages/documents.py`（「可信文档库」），支持拖入上传、对账差异明细表、安全徽章、勾选纳入对话与一键携带提问。
- **知识沉淀**：新增 [knowledge/07_phase7_byod_and_anti_poisoning.md](../knowledge/07_phase7_byod_and_anti_poisoning.md)。

### 实测验证结果
- **10 组真实数仓锚定对抗红队基准**（`data/reports/phase7_security_redteam_report.md`）：
  - 恶意篡改年报检出率：**100.0%（5/5）**；
  - 间接提示词注入拦截与脱敏率：**100.0%（3/3，含零宽字符绕过）**；
  - 正版一致年报误报率：**0.0%（0/2，最大偏差 0.00%）**；
  - 跨页万元表格解析消融：`Table-Aware + 单位继承` 对账 `verified_consistent`（0.00%），传统 `pypdf` 丢单位误判 `conflict_suspected`。
- **单元测试与运行验收**：
  - `tests/test_phase5_api_eval.py` + `tests/test_phase6_storage_parallel.py` + `tests/test_phase7_byod_security.py`：**11/11 passed（4.63s，0 warnings）**；
  - Streamlit 3 页应用 Agent API 无头实测（`chat` + `documents`）：`status: "ready"`，控制台零告警。

---

## 2026-12-08 | Phase 8：Deep Research 多专家并行尽调、HITL 断点恢复与反方矛盾审计

### 核心修改
- **Deep Research 多智能体状态机**（`src/company_agent/research/`）：
  - `state.py`：定义 `ResearchSubTask`、`ExpertFinding`、`ContradictionAlert` 及带 `Annotated[..., operator.add]` 归约器的 `DeepResearchState`；
  - `contradiction_rules.py`：实现 5 条确定性跨源尽调异常检测规则（研发费用 vs 研发招聘背离、净利润 vs 经营现金流含金量背离、高资产负债率杠杆预警、研发招聘密度落后同行、注册-办公远距离分离）；
  - `graph.py`：构建 `DeepResearchOrchestrator`，串联 `generate_outline → human_review_gate (LangGraph 原生 interrupt() + MemorySaver) → Send API 4 专家真并行扇出 → critic_contradiction_audit (规则+反方 LLM 双重质证) → compile_final_report`；
  - `report_exporter.py`：实现零重型依赖的自包含交互式单文件 HTML 尽调报告（内嵌 Apache ECharts 图表 + 打印友好 CSS + Markdown 源码）。
- **FastAPI & Streamlit Page 4 接线**：
  - `server.py`：新增 `POST /api/research/start`、`POST /api/research/resume` 与 `GET /api/research/{thread_id}`；
  - 新增 Page 4 `app/app_pages/research.py`（「深度尽调」），完整支持大纲生成、HITL 挂起编辑、并行加速 KPI、反方矛盾卡片、双图预览及 HTML/Markdown 一键导出。
- **知识沉淀**：新增 [knowledge/08_phase8_deep_research_multi_agent.md](../knowledge/08_phase8_deep_research_multi_agent.md)（含 V2 算法岗简历终极话术）。

### 实测验证结果
- **自动化测试与运行检查**：
  - `tests/test_phase5..8*.py`：**14/14 passed（5.18s，0 warnings）**，实测验证 `interrupt()` 挂起恢复、`Send` 4 专家并发加速比 `>= 1.8x`、5 规则全命中及 4 页 Streamlit 渲染；
  - Streamlit 4 页应用 Agent API 无头实测：`status: "ready"`，零告警。
- **真实 DeepSeek 端到端对比实测**（`data/reports/phase8_deep_research_benchmark.md`）：
  - 中科创达（300496）：5/5 维度覆盖，端到端 `27.77s` 输出 `5,216` 字带图成品尽调报告；
  - 科大讯飞（002230）：5/5 维度覆盖，端到端 `27.75s` 输出 `5,266` 字成品报告，确定性规则引擎检出 `1` 项真实跨源异常预警（并顺带修正了 Critic 计时截断点，确保纯并行阶段墙钟加速比精确无混杂）。
