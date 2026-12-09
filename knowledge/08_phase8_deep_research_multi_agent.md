# Phase 8 深度学习笔记：Deep Research 多专家并行尽调（LangGraph Send + HITL + 反方 Critic）

> **适用读者**：冲刺 **大模型 Agent / AI 应用算法岗** 的同学。
> **本阶段核心亮点**：彻底告别“单路聊天机器人”，用工业级 **LangGraph `Send` Map-Reduce 真并行扇出 + 原生 `interrupt()` 人在回路断点恢复 + 规则/LLM 双重反方风控矛盾审计 + 自包含交互式 HTML 报告导出** 打造可对标 Perplexity Deep Research 的深度尽调引擎。

---

## 一、如何避免“伪多智能体”？（核心架构设计）

很多学生项目的 Multi-Agent 会被资深面试官一眼识破为“串行多 Prompt 表演剧”（更慢、更贵、信息逐层失真）。Phase 8 通过 **4 项硬核工程约束** 解决全部痛点：

### 1.1 真正的 Human-in-the-Loop（`interrupt()` + Checkpointer）
- 不是在前端拼两个普通表单，而是在 [graph.py](../src/company_agent/research/graph.py) 的 `human_review_gate` 节点调用 LangGraph 原生 **`interrupt(payload)`**，依托 `MemorySaver` Checkpointer 按 `thread_id` 真实挂起状态机；
- 用户在 Page 4「深度尽调」中勾选启用专家、改写子课题调研重点、补充全局指令后，前端调用 `POST /api/research/resume`，后端执行 **`Command(resume=...)`** 从挂起断点无损恢复执行。

### 1.2 LangGraph `Send` API 真并行扇出 + `operator.add` 归约器
- 在 [state.py](../src/company_agent/research/state.py) 中，将并发汇聚字段定义为 `Annotated[list[dict[str, Any]], operator.add]`；
- `_fan_out_experts` 返回 `[Send("run_expert", {...}) for task in approved_tasks]`，将 4 位重型领域专家（**财务健康 + AST 沙箱 / 研发与 AI 人才基准 / 空间布局与集群 / 年报定性与顶刊方法论**）在同一 Superstep 中真并行调度，本地 GPU 检索受 `_gpu_lock` 保护，4 路云端 DeepSeek 推理真正并发重叠！
- **与 Phase 6 的呼应（面试加分洞察）**：Phase 6 中 Node 2 工具并发仅 1.33x（因为 DuckDB/GPU 是毫秒级，只有 SQL 1 个重型 LLM 调用）；而 Phase 8 中 4 位专家**各自都需要重型 LLM 推理**，没有超短木板，并发收益大幅释放！

### 1.3 打破群体附和（Groupthink）：规则 + LLM 双重反方风控 Critic
- 单靠 LLM 做 Critic 容易“客套附和”或漏掉跨表定量背离；我们在 [contradiction_rules.py](../src/company_agent/research/contradiction_rules.py) 中内置了 **5 条确定性跨源商业尽调异常检测规则**：
  1. `rd_spend_vs_rd_hiring_divergence`：财报研发费用大涨 vs 招聘大数据研发岗收缩；
  2. `profit_vs_ocf_divergence`：账面净利润为正但经营现金流为负或净现比 `< 50%`；
  3. `high_leverage_roe_dependency`：资产负债率 `>= 65%` 财务杠杆依赖预警；
  4. `rd_density_below_industry_benchmark`：研发招聘占比落后同行业均值 `>= 10pp`；
  5. `hq_office_spatial_separation`：注册地与办公地直线距离 `>= 100 km` 治理关注。
- 规则层产出的零幻觉定量预警，与 4 位专家的强类型 `ExpertFinding` 一并交给 **Devil's Advocate 反方风控专家 LLM**，输出按 `high / medium / low` 分级的 `ContradictionAlert` 及面向管理层的尽调核实清单。

### 1.4 零运维自包含交互式 HTML 成品报告（[report_exporter.py](../src/company_agent/research/report_exporter.py)）
- 遵循 DEC-009，避免在 7.3GB WSL 上装重型 Chromium/WeasyPrint；导出单个 `.html` 文件，内嵌真实可悬停交互的 **Apache ECharts 财务成长图与研发人才对标图** + 风险矛盾卡片 + `@media print` 打印友好排版（浏览器 `Ctrl+P` 即得高清 PDF 研报），同时提供 Markdown 源码导出。

---

## 二、实测验收与 V1 Single-Agent vs V2 Deep Research 对比

- **自动化单测（[test_phase8_deep_research.py](../tests/test_phase8_deep_research.py)）**：
  - 5 大跨源矛盾规则全命中、LangGraph `interrupt()` 挂起与 `Command(resume=...)` 无损恢复、`Send` 4 专家并发加速比实测 `>= 1.8x`、HTML 导出器与 Streamlit Page 4 无头渲染全过（Phase 5–8 合并 **14/14 passed，0 warnings**）。
- **真实 DeepSeek 端到端对比实测（[phase8_deep_research_benchmark.md](../data/reports/phase8_deep_research_benchmark.md)）**：
  - **中科创达（300496）**：4 专家并行 + 反方 Critic + 5,216 字带图尽调成品报告总耗时 **27.77s**（相比 V1 单 Agent 21.68s 仅增加 ~6s，维度覆盖 `5/5`）；
  - **科大讯飞（002230）**：4 专家并行 + 反方 Critic + 5,266 字成品报告总耗时 **27.75s**，确定性规则引擎在真实数据上自动检出 **1 项真实跨源异常预警**。
  - *(踩坑复盘：初版计时点错放在 Critic LLM 之后，把 Critic ~6s 混入了 `parallel_wall_s`；通过数据复盘立即定位并修正为在进入 Critic 首行截断，确保前端 KPI 精确反映纯并行阶段加速比！)*

---

## 三、V2 简历终极升级话术（算法 / Agent 岗直接复用）

> - **可信 BYOD 动态文档入库与反投毒体系（Phase 7）**：针对企业 RAG 恶意篡改年报与间接提示词注入风险，构建 `PyMuPDF + pdfplumber` 表格感知与跨页货币单位继承解析器（单卡 8GB 零显存争抢）；设计物理隔离向量库 `user_uploaded_docs` + 依托 949 列权威财务面板的 **跨源财务锚点自动对账门禁** + 零宽字符剥离与 `<untrusted_user_document>` XML 数据/指令隔离防线。在 10 组真实数仓锚定对抗红队上实现 **篡改检出率 100%（5/5）、间接提示词注入拦截率 100%（3/3）、正版误报率 0%（0/2）**，跨页万元财报解析消融完胜 `pypdf` 基线。
> - **Deep Research 多智能体并行尽调与 HITL（Phase 8）**：基于 LangGraph 原生 `interrupt()` Checkpointer 实现人在回路研究大纲审核与无损恢复，利用 `Send` API 并行扇出财务/人才/空间/年报 4 大领域专家（输出强类型 `ExpertFinding` 防长报告数值漂移），引入 **规则 + LLM 双重反方风控 Critic** 专攻跨源矛盾发现（研发费用 vs 研发招聘背离、利润 vs 经营现金流净现比等），并输出内嵌交互式 ECharts 图表的自包含商业尽调报告；端到端 ~28s 生成 5,200+ 字深度研报。
