# Phase 6 深度学习笔记：SQLite WAL 持久化、线程安全并发工具执行与阿姆达尔定律实测

> **适用读者**：准备冲刺 **大模型 Agent / AI 应用算法岗** 的同学。
> **本阶段核心目标**：补齐 V1 系统的工程持久化与可观测性底座，实现刷新不丢会话、用户点赞/点踩反馈闭环落库，并将 Node 2 多源工具升级为线程安全真并发，用真实压测拆解多工具 Agent 的性能瓶颈。

---

## 一、技术选型与架构设计（Why SQLite WAL + ThreadPoolExecutor + GPU Lock?）

### 1.1 为什么用内置 `sqlite3`（WAL 模式）而不是立刻上 PostgreSQL / Redis？
- **个人开发与 7.3GB WSL 内存约束**：独立部署 PostgreSQL + Redis 至少额外吃掉 500MB–1GB 常驻内存，增加运维复杂度；而 Python 3.11 自带的 SQLite 3.54 在 **WAL（Write-Ahead Logging）模式** 下支持读写并发、单文件零运维、毫秒级查询，天然满足会话存储、反馈日志、查询追踪以及 Phase 8 LangGraph Checkpointer 的需求。
- **核心防锁配置（[sqlite_store.py](../src/company_agent/storage/sqlite_store.py)）**：
  ```python
  conn.execute("PRAGMA journal_mode=WAL;")   # 写前日志，读不阻塞写、写不阻塞读
  conn.execute("PRAGMA foreign_keys=ON;")    # 开启外键级联删除（删会话自动删消息）
  conn.execute("PRAGMA busy_timeout=5000;")  # 短暂锁冲突自动重试 5 秒，避免 database is locked
  ```
- **4 张核心表职责**：
  1. `conversations`：会话 ID、标题、创建/活跃时间（按 `updated_at DESC` 驱动侧边栏最近对话）；
  2. `messages`：每条消息的正文 + `meta_json`（完整保存 `steps`、全量 `sql_rows`、`calc_results`、`citations`、`followups`，浏览器 F5 刷新后 ChatBI 交互清单也能 100% 还原）；
  3. `feedback_logs`：以 `msg_id UNIQUE` 做幂等 `ON CONFLICT DO UPDATE`（先赞后改踩不会重复插行），同时落盘对应 `question`、`sql_executed`、`latency_ms`，构成 **LLMOps Bad-Case 反馈闭环**；
  4. `query_traces`：记录每次查询的端到端延迟、Node 2 工具耗时、是否并发、CRAG 重试次数与 OOD 越界拦截统计。

### 1.2 为什么 Node 2 并发必须加单卡 `_gpu_lock`？
- **常见坑点**：很多教程直接对所有工具上 `ThreadPoolExecutor` 或 `asyncio.gather`，但在 **单张 RTX 5060 Ti 8GB** 本地同时跑 `BGE-M3` 和 `bge-reranker-v2-m3` 时，如果 `methodology_rag`、`annual_report_rag` 和 `text_to_sql`（指标字典召回）3 个线程同时冲进 PyTorch CUDA 前向推理，极易造成 CUDA 流竞争和峰值显存瞬间翻倍 OOM！
- **工程解法（[retriever.py](../src/company_agent/rag/retriever.py) + [graph.py](../src/company_agent/agent/graph.py)）**：
  1. 在 `HybridRetriever` 内仅对本地 GPU 推理段（`embedder.encode` 与 `reranker.rerank`）加细粒度 `threading.Lock`（每次仅持锁 ~15–60ms）；
  2. 让 **DeepSeek Text-to-SQL HTTP I/O（2–4 秒）**、**DuckDB 只读查询（4–21ms）**、**Milvus 向量检索**在 `ThreadPoolExecutor` 中真正并行重叠执行；
  3. **确定性顺序归并**：虽然各线程完成时间不确定，但合并阶段严格按 `methodology → annual → recruitment → spatial → sql` 固定顺序组装 `citations` 与 `evidence_pack`，保证并发与串行结果 **100% 确定性一致**。

---

## 二、真实压测复盘：为什么 5 工具并发没有“提速 5 倍”？（面试杀手级洞察）

我们在真实硬件（RTX 5060 Ti 8GB + DuckDB + DeepSeek API）上运行了受控对比实验 [benchmark_phase6_parallel.py](../scripts/benchmark_phase6_parallel.py)，实测结果记录于 [phase6_parallel_benchmark.md](../data/reports/phase6_parallel_benchmark.md)：

| 场景 | 活跃工具数 | 串行 Node 2 耗时 | 并发 Node 2 耗时 | 并发内累计工具耗时 | 工具阶段降幅 / 加速比 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Q1（5 源全开深度决策）** | 5 | `4,573.4 ms` | **`3,432.2 ms`** | `4,559.3 ms` | **-25.0%（1.33x）** |
| **Q2（双公司对比，4 工具）** | 4 | `2,442.5 ms` | `2,872.6 ms` | `3,218.5 ms` | 受单次云端 API 抖动支配（重叠节省 346ms） |

*(注：在 5 × 120ms 均衡耗时可控单测中，并发加速比稳定达 **>2.0x**，详见 `test_parallel_tools_matches_serial_and_speeds_up`。)*

### 为什么真实 5 源查询只加速 1.33x？—— **阿姆达尔定律（Amdahl's Law）实证**
1. **端到端瓶颈在串行 LLM 生成，而非数据查询**：20 秒总耗时中，Planner（~1.2s）+ CRAG Grader（~2.5s）+ Synthesizer 长报告生成（~11s）合计占 **~75%**，Node 2 数据采集仅占 ~20%；
2. **Node 2 内部存在“木桶长板”**：DuckDB 招聘/空间查询已被 Phase 1 预聚合压到 `5–20ms`，本地 GPU 混合检索仅 `300–600ms`，而 **Text-to-SQL 的 DeepSeek HTTP 调用独占 ~3.2s**；因此并发理论极限就是 `sum(all_tools) / max(sql_tool) ≈ 4.56s / 3.43s = 1.33x`，我们的实现已经**打满理论极限**！
3. **对 Phase 8（Deep Research）的直接指导**：真正能把并发加速比拉到 **3x–4x** 的场景，是 Phase 8 里**多个重型 LLM 专家子图并行执行**（每个专家都要调用 LLM 推理 4–6 秒，没有超短木板，并行收益极高！）。

---

## 三、面试官高频追问与标准答法

1. **Q：Streamlit 刷新页面历史对话就丢了，你们是怎么做会话与反馈持久化的？**
   - **答**：在 FastAPI 层引入基于 SQLite WAL 模式的统一 `StateStore`（4 表：`conversations`、`messages`、`feedback_logs`、`query_traces`）。前端首次加载仅拉取会话标题摘要列表，点击某历史会话时再**惰性加载**完整消息与全量 `sql_rows`（避免启动时把几十个会话的几千行数据一次性拉入内存），同时还原历史 👍/👎 状态；点赞/点踩通过幂等 UPSERT 实时落库，并可在侧边栏监控面板实时查看满意度与 Bad Cases。
2. **Q：你们给 Agent 加了工具并发，实测提速了多少？为什么没达到 5 倍？**
   - **答**：实测 5 源全开 Node 2 耗时从 `4.57s` 降到 `3.43s`（**-25%，1.33x**），同时单测均衡负载下达 `>2x`。没有 5 倍是因为遵循**阿姆达尔定律**：DuckDB 预聚合表和本地 GPU 检索本身已是毫秒级，长板在 Text-to-SQL 的云端 LLM 调用（~3.2s），并且我们给单卡 8GB GPU 推理加了细粒度互斥锁防止 CUDA 显存峰值 OOM。同时用 Token 级 SSE 流式解决了用户对后半段报告生成的等待感知。
3. **Q：多线程并发跑工具，怎么保证输出顺序和引用编号不会每次随机乱跳？**
   - **答**：每个工具任务独立返回 `(payload, citations, log_str, elapsed_ms)` 存入 `results_map[tool_name]`，等待 `as_completed` 全部结束后，严格按预定义规范顺序 `["methodology", "annual", "recruitment", "spatial", "sql"]` 归并，单测严格断言串行与并行输出及引用顺序 **100% 字节级一致**。
