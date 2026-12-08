# Phase 5 深度教学笔记：端到端消融评测、FastAPI SSE 服务化与简历/面试终极话术包

> **阅读目标**：本文档分两部分——前半部分面向初学者讲透 **端到端评测设计 + FastAPI Lifespan/SSE 流式服务化 + Streamlit 前后端解耦**；后半部分直接为你沉淀 **可直接粘贴到简历的 STAR 量化项目经历** 与 **RAG/Agent 岗位面试官 10 大连环深挖标准答法**。

---

## 第一部分：Phase 5 核心工程技术详解（面向初学者）

### 1. 为什么做“三系统端到端消融评测”（`src/company_agent/eval/benchmark.py`）？
在简历上写“实现了 Agentic RAG 系统，效果很好”是毫无说服力的；面试官一定会追问：“**你比普通 RAG 好在哪里？有没有量化数据？**”

我们设计的评测体系严格遵守 **3 条科学评测红线**：
1. **严格防数据泄漏**：`evaluation_seed.jsonl`（10 题）与 `data/eval/multi_source_benchmark.jsonl`（6 题）从未进入任何知识库或向量索引。
2. **三系统纵向对照**：
   - **System A（Naive Dense RAG）**：未清洗年报 + 纯 Dense 检索；
   - **System B（Hybrid + Rerank RAG）**：清洗年报 + BGE-M3 Hybrid(RRF) + `bge-reranker-v2-m3` 精排（无 Agent 与工具）；
   - **System C（Full CompanyAgent）**：完整 LangGraph 5 节点状态机 + 实体路由 + 949 列 Schema-Aware SQL + 900 万招聘热表 + 空间工具 + AST 沙箱。
3. **确定性多格式事实核验**：针对中文财经数字常出现 `17.42 亿` / `1,741,858,644` 等等价写法，我们用 `check_required_groups()` 做确定性多格式命中检查，100% 客观可复现，杜绝“让大模型给自己打分”造成的裁判漂移。

#### 真实端到端评测结果（16 题 × 3 系统 = 48 次实测，见 `data/reports/phase5_e2e_benchmark.md`）

| 系统架构 | Suite 1 年报事实查找 (10题) | Suite 2 跨源多跳/计算/MD&A (6题) | 综合准确率 | 引用溯源率 | 平均耗时 (s) | 平均 Token |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: |
| **A. Naive Dense RAG (Raw)** | 100.0% | 0.0% | **62.5%** | 100% | 1.13 | 2,043 |
| **B. Hybrid + Rerank RAG (Cleaned)** | 100.0% | 0.0% | **62.5%** | 100% | 1.60 | 2,279 |
| **C. CompanyAgent (Agentic RAG)** | **100.0%** | **100.0%** | **100.0%** | **100%** | **5.61** | **3,888** |

> **最精彩的一个实战案例（`ms_06` 江化微 2019 客户集中度）**：
> 这道题的答案明明就在 2019 年报里，但 System A 和 System B **全部答错**！为什么？因为 20 家上市公司的年报里都有结构几乎一模一样的“前五名客户销售情况”表格，全局裸搜 Top-5 召回了其他公司的客户表！而 CompanyAgent 通过 `EntityResolver` 先锁定 `stock_code == "603078"` 做 Milvus 标量过滤，仅用 **2.86 秒** 就精准定位到江化微 PDF 第 18 页（20,331.43 万元 / 41.47%）！

---

### 2. FastAPI `lifespan` 单例托管 + SSE 流式推送（`src/company_agent/api/server.py`）
- **为什么必须用 `lifespan` 单例，而不能在每个接口里现加载模型？**
  - 本地加载 `BGE-M3` + `bge-reranker-v2-m3` 到 RTX 5060 Ti 需要 ~3 秒且占 2.2 GB 显存。如果每次 HTTP 请求都新建模型，不仅慢 10 倍，并发 3 个请求就会直接炸显存（CUDA OOM）。
  - 使用 FastAPI `@asynccontextmanager async def lifespan(app)`，在服务启动时一次性加载并常驻显存，服务退出时在 `finally` 里优雅调用 `unload()` 和 `store.close()` 回收资源。
- **什么是 SSE（Server-Sent Events，`POST /api/stream`）？为什么比普通 HTTP 体验好 10 倍？**
  - 普通 HTTP 请求在 5 源深度分析时要白屏干等 18 秒；
  - SSE 保持一条单向长连接（`media_type="text/event-stream"`），后端每跑完一个 LangGraph 节点（`understand_and_plan` → `execute_tools` → `grade_and_verify` → `synthesize_report`）就立刻推送一行 `data: {...}\n\n`，前端 Streamlit 实时刷新状态卡片，用户能清晰看到 Agent 正在查哪个库、跑了什么 SQL、算了什么指标！
- **依赖注入可测性**：`create_app(orchestrator=..., resolver=...)` 允许 `pytest` 注入轻量替身，在 0.1 秒内完整测试 `/health`、`/api/companies`、`/api/query` 和 `/api/stream` 全部路由协议。

### 3. 一键本地启动演示指南
```bash
# 终端 1：启动 FastAPI 后端（自动加载 ~/.bashrc 中的 DEEPSEEK_API_KEY 与本地 GPU 模型）
HF_HUB_OFFLINE=1 uv run uvicorn company_agent.api.server:app --host 0.0.0.0 --port 8000

# 终端 2：启动 Streamlit 企业智能分析工作台
uv run streamlit run app/streamlit_app.py

# （可选）切换至 Docker Milvus Standalone 生产模式：
MILVUS_URI=http://localhost:19530 uv run python scripts/run_phase2_index.py --stage all
MILVUS_URI=http://localhost:19530 HF_HUB_OFFLINE=1 uv run uvicorn company_agent.api.server:app --port 8000
```

---

## 第二部分：简历可直接复制的 STAR 项目话术（100% 真实量化数据）

### 版本 A：精简 4 条版（适合 1 页校招/社招简历）

> **CompanyAgent — 面向 A 股上市公司的多源异构企业智能分析与商业决策 Agentic RAG 系统**（独立开发 / 核心主导）
> *技术栈：Python 3.11、LangGraph、DuckDB、Parquet、Milvus (Lite/Standalone)、BGE-M3、bge-reranker-v2-m3、DeepSeek API、FastAPI (SSE)、Streamlit*
>
> - **多源异构数据底座与冷热分层**：基于 DuckDB + ZSTD 分区 Parquet 构建企业分析数仓，采用非固实 RAR5 分年流式 ETL（2GB 内存封顶、跳过 32GB 冗余 `.dta`）清洗近 **900 万条（8,996,141）**招聘明细、**50 万行 × 949 列**财务面板及 7.4 万条地理坐标，自动剥离 **164 万条**正文隐藏广告水印；实现热表查询 **4ms**、900 万明细单公司扫描 **21ms**，避免海量结构化数据盲目向量化。
> - **双阶段混合检索与原生模型推理**：绕开 `FlagEmbedding` 重依赖，基于 `transformers` + `sparse_linear.pt` 在单卡 RTX 5060 Ti（8GB）实现 FP16 原生 **BGE-M3（Dense+Sparse）** 与 **`bge-reranker-v2-m3`** 精排；基于统一 `MilvusClient` 抽象，开发与离线 CI 采用 Milvus Lite 轻量化验证，服务化部署通过 `MILVUS_URI` 无缝切换至 Docker Milvus Standalone。在隔离评测集上，5 步文本清洗使 Sparse Recall@1 翻倍（**20% → 40%**），Hybrid(RRF)+Rerank 使 **Recall@1 从 60% 提升至 90%（+30pp），MRR@5 从 0.740 提升至 0.9333（+26.1%）**。
> - **949 列超宽表 Schema-Aware Text-to-SQL 与安全沙箱**：整合 950 条国泰安指标公式字典入库 Milvus，针对复合问题设计**多指标子查询拆解 Schema Linking** 动态选列（Token 降低 >95%），结合只读 SQL 白名单护栏与 DuckDB 报错 **Self-Correction 自动纠错闭环**；手写受限 **AST 白名单计算沙箱**（内置 CAGR/杜邦/同比等函数，彻底封杀 `eval` 注入），消除 LLM 心算幻觉。
> - **LangGraph 5 节点 Agentic 编排与产品级双页交互工作台**：构建 `Planner → Multi-Tool → CRAG 反思与沙箱计算 → 条件改写重试 → STAR-V 溯源合成` 状态机，支持多轮上下文记忆、实体代词继承与 Token+Node 双流 SSE；基于 Streamlit 1.68 打造“多轮智能决策对话 + 全 A 股 5,979 家企业 ECharts 毫秒级全景看板”双页产品并根治 CommonMark 中文加粗边界渲染缺陷。端到端 3 系统消融评测中，综合准确率由普通 RAG 的 **62.5%** 提升至 **100.0%**（跨源多跳/计算任务 **0% → 100%**），引用溯源率达 **100%**，全仓 **27/27** 单元测试零警告通过。

---

## 第三部分：面试官 10 大连环深挖标准答法速查

1. **为什么不用普通 RAG 把招聘和财务 CSV 全向量化？**
   → 答“冷热分层 + 检索 vs 聚合本质差异”：向量适合语义 Top-K，算不了 900 万条趋势聚合和行业中位数；DuckDB + ZSTD Parquet 仅占 3.56 GB 且查询 4~21ms，向量库只留 1.2 万条高价值非结构化文本与指标字典。
2. **7.3GB 内存机器怎么洗 3.75GB RAR5（解压超 42GB）？**
   → 解析 RAR5 头文件发现是非固实归档且含 32.4GB 冗余 `.dta` → `7zz` 按年单文件抽取 `.csv` → DuckDB `memory_limit='2GB'` + `preserve_insertion_order=false` + 磁盘溢写目录 → 写完即删临时 CSV，全程 58.8s 零 OOM。
3. **你们消融实验为什么等权 Hybrid(RRF) 单独用比纯 Dense 略低，加 Rerank 后才暴涨？**
   → 等权 RRF 易被弱路（Sparse 噪音）拉低 Top-1，但有效扩大了一阶段 Recall@20 覆盖；二阶段 Cross-Encoder 对 `[Query, Doc]` 做全注意力交叉交互，精准把真正证据拉到 Top-1（Recall@1 60%→90%，MRR@5 0.740→0.9333）。
4. **949 列财务表怎么做好 Text-to-SQL？**
   → 950 条指标字典向量化 + **多指标子查询拆解**（解决 Phase 2 实测发现的单一指标簇霸榜问题）动态压缩到 Top-18 列 + DuckDB 只读护栏（禁多语句/17 个写关键字/强制 LIMIT）+ 报错回传 LLM Self-Correction 重试。
5. **怎么防止 Agent 里的 Python 计算被 Prompt 注入执行恶意代码？**
   → 绝不用裸 `eval()`/`exec()`，用 `ast.parse(..., mode='eval')` 白名单递归求值器，彻底封杀 `ast.Attribute`（杜绝 `().__class__.__bases__` 逃逸）、禁止 `import`、限制幂指数 `<=100` 和嵌套深度 `<=40`，并有红队单测覆盖。
6. **为什么用 LangGraph 5 节点受控状态机而不是自由 ReAct 循环？**
   → 兼顾可控性、低成本与防死循环：Planner 强类型 JSON 路由，简单查找走高置信度快通道（Cross-Encoder ≥ 0.85 免一次反思 LLM 调用），复杂题多源并行采集；CRAG 条件边绑定 `retry_count < max_retries` 严格防死循环。
7. **实体消歧怎么处理历史曾用名（如“深发展A”→“平安银行”）？**
   → 从 1990–2025 面板与年报聚合构建 5,979 家公司主表与 16,128 条别名表，启动加载内存字典（<50ms），4 级匹配 + 最长别名消费掩码扫描，零 LLM 成本实现亚毫秒归一化。
8. **怎么在 8GB 显存显卡上同时跑 BGE-M3 和 bge-reranker-v2-m3？**
   → `torch.inference_mode()` + `FP16`（双模型共占 ~2.2GB）+ 原生 `transformers` 加载 `sparse_linear.pt` 绕开 `FlagEmbedding` 重依赖 + 分批编码与显式 `unload()` 显存回收。
9. **Milvus Lite 和 Docker Milvus Standalone 怎么选型和切换？**
   → 开发/CI 用 Lite 零容器省内存，生产/并发演示通过 `MILVUS_URI=http://localhost:19530` 一键切 Docker Standalone（统一 `MilvusClient` 抽象，零业务代码改动），同时分享我们踩过的 Milvus Lite 3.2 `released` 状态与 `pymilvus 3.0` 主键返回键名变更坑。
10. **如果让你把这个系统升级到真正的生产高并发环境，下一步会优化什么？**
    → ① Milvus 切换分布式/Standalone + Dense 索引由 `FLAT` 升为 `HNSW`；② Node 2 多源工具改为 `asyncio.gather` 真正异步并发执行（复杂查询 19s 可进一步压到 ~10s）；③ 引入 Redis 语义缓存与 LangSmith/OpenTelemetry 全链路监控；④ 对年报复杂跨页表格引入多模态版面解析（MinerU/Docling）做精细化升级。

---

## 第四部分：产品级双页交互重构与踩坑复盘（Phase 5.5 进阶笔记）

> 初版工作台只有“单次表单 + 按钮”，缺少连续对话能力，且存在中文加粗语法原样暴露的问题。本节记录我们如何把“能跑通的测试台”升级成“拿得出手的产品级双页工作台”。

### 4.1 为什么 `呈现**“北京+深圳”双核布局**` 不会加粗？（CommonMark 规范深挖）
- **根因**：Streamlit / React 前端底层使用 `react-markdown`（遵循 CommonMark 规范）。根据 CommonMark 规则，一个开头的 `**` 只有在满足 **left-flanking delimiter run** 时才会被识别为“加粗开始”——当 `**` **左侧紧贴汉字（非空白、非标点）且右侧紧贴中文标点（如 `“`、`（`、`《`）** 时，解析器会判定它不合法，直接按普通星号原文输出！
- **工程根治（`src/company_agent/agent/markdown_utils.py`）**：
  - 绝不能用简单全局 `.replace("**", " ** ")`（会破坏代码块、乘方运算 `2**3` 和 Markdown 表格）；
  - 我们实现了 `normalize_cjk_markdown()`：先将围栏代码块（```` ```...``` ````）和行内代码（`` `...` ``）分段保护跳过，仅在正文里用正则捕获成对 `**...**`，当左侧紧邻非空白且内部以标点开头（或右侧紧邻非空白且内部以标点结尾）时，精准在外侧补齐 1 个半角空格：
    - `呈现**“北京+深圳”双核布局**` → `呈现 **“北京+深圳”双核布局**`（前端完美加粗）；
  - 后端 Node 5 最终输出与前端打字机流式渲染均做幂等清洗，确保流式与最终落盘零闪烁。

### 4.2 多轮连续对话的核心设计：不仅传 `history`，更要解“代词继承”
- **问题**：用户在第 1 轮问了中科创达（300496），第 2 轮直接追问“那它的研发人员占比和行业比怎么样？”——如果后端只靠当前句做实体识别，根本抽不出 `300496`！
- **解决（`src/company_agent/agent/graph.py`）**：
  1. `QueryRequest` 接收最近多轮 `history: list[ChatTurn]`；
  2. Node 1（`understand_and_plan`）先对当前句调用 `EntityResolver`；若当前句未出现明确企业名，自动倒序扫描 `history` 最近轮次继承目标企业实体；
  3. 同时将最近对话摘要注入 Planner 与 Synthesizer Prompt，让模型既能准确调用 DuckDB/Milvus 工具，又能保持上下文连贯回答。

### 4.3 真 Token 级流式 + 节点时间轴双流协议（SSE）
- 为了避免用户看着进度条等 10 秒然后报告整段“啪”一下弹出，我们将 `CompanyAgentOrchestrator.stream_events()` 拆为两段：
  - **前半段（Node 1 → Node 4）**：通过 `_pre_synth_graph.stream()` 实时推送 `event: "node_complete"`，前端在 `st.status(..., type="compact")` 内部用 `thinking.status(..., type="step")` 渲染流畅的推理时间轴；
  - **后半段（Node 5 报告合成）**：调用 `llm.stream_chat()` 逐 token 推送 `event: "token"`，前端在 `st.empty()` 中实时更新打字机正文，并在收尾推送携带 `sql_rows` / `calc_results` / `citations` / 3 条动态 `followups` 追问胶囊的最终 `node_complete`。

### 4.4 为什么采用“双页工作台（智能决策对话 + 企业全景看板）”？
- **Page 1（`app/app_pages/chat.py`）**：对标 ChatGPT/Claude 的现代对话界面（`st.chat_input(submit_mode="stop")`、侧边栏新建/切换历史会话、折叠式 SQL/沙箱/引用抽屉、`st.feedback("thumbs")`、底部追问胶囊与中断重试）；
- **Page 2（`app/app_pages/panorama.py`）**：直连 DuckDB 统一数仓（新增 `GET /api/company/{stock_code}/panorama`，零 LLM 成本、毫秒级响应），支持搜索全 A 股 **5,979 家**任意公司，即时展示 4 张核心 KPI 卡片 + 3 张 Apache ECharts 交互图表（财务成长与研发费用率、研发人才密度 vs 行业均值、异地招聘 Top 城市）+ 区域集群与财务明细表，并提供**一键携带预置 Prompt 跳转 Page 1 深度对话**的闭环体验。

### 4.5 附赠避坑：`pymilvus` 内置 `MILVUS_URI` 环境变量冲突
- `pymilvus` 在被 `import` 时会自动读取环境变量 `MILVUS_URI`，并强校验它必须以 `http://` 或 `https://` 开头。若本地测试将 `MILVUS_URI` 设为 `.db` 文件路径会直接触发 `ConnectionConfigException`。
- **修复**：在 `src/company_agent/config.py` 中优先读取自定义 `COMPANY_AGENT_MILVUS_URI`（支持本地 `.db` 与远程 URI），次选 `MILVUS_URI`（兼容远程 Docker Standalone 切换），彻底消除冲突。

### 4.6 工业级必考护栏：为什么垂直领域 Agent 不能顺手“帮用户写冒泡排序”？
- **真实线上暴露**：早期评测只覆盖了领域内正样本与 SQL/AST 注入红队，缺少 **OOD（Out-of-Domain）领域越界红队**。当用户问“帮我用python写一个冒泡排序”时，5 个企业工具全为 `false`，但状态机仍无条件流入 Node 5 Synthesizer，导致底层通用 LLM 顺手给出了冒泡排序代码，破坏了垂直企业分析系统的边界可信度并浪费 Token。
- **三重纵深修复（`state.py` + `prompts.py` + `graph.py`）**：
  1. **意图护栏**：在 `ExecutionPlan` 新增 `out_of_domain` 与 `capability_intro`，Planner 第 0 步优先判越界（即使历史对话出现过公司名也强制判越界）；
  2. **结构性双锁与状态机短路**：Node 1 增加兜底校验（未命中任何企业分析工具即强制降级 `out_of_domain` 并清空历史继承实体），通过 `_route_after_plan` 条件边直接路由至确定性 `_node_guardrail_response` 节点结束，**零工具调用、零 Synthesizer LLM 消耗**（实测约 1 秒返回礼貌拒答与 3 条 A 股引导建议）；
  3. **Synthesizer 铁律 0**：纵深兜底禁止输出通用代码或领域外闲聊。
- **面试高光话术**：面试官问“垂直 Agent 怎么做安全与防越界”时，可以直接讲这个真实闭环——**意图护栏 + 零工具结构性双锁 + LangGraph 条件短路节点 + OOD 自动化红队单测（29/29 通过）**。
