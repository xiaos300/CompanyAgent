# Phase 4 深度教学笔记：LangGraph 状态机编排、CRAG 反思重试与多源商业决策合成（面向初学者）

> **阅读目标**：读完本文档后，你能透彻理解为什么工业界用 **LangGraph 状态机（StateGraph）** 替代传统无约束 ReAct 循环？什么是 **CRAG（Corrective RAG）**？怎么设计**条件边防死循环**？怎么做到简单题走快通道省钱、复杂题 5 源联动 + 沙箱零心算？

---

## 1. 先问一个核心问题：为什么不用传统的“单循环 ReAct Agent”？

很多教程教的 Agent 是把 10 个工具丢给一个 `while True` 的 ReAct 循环，让 LLM 自己反复“思考 → 调工具 → 看结果 → 再思考”。在真实企业项目里，这种做法有 **4 大致命伤**：
1. **不可控与高延迟**：简单查个证券简称，ReAct 也可能来回多调 3 次工具，耗时飙到 30 秒、烧掉上万 Token；
2. **容易陷入死循环**：查不到年报原文时，LLM 反复用一模一样的关键词重试，白白耗尽步数；
3. **缺少独立校验环节**：ReAct 拿到脏数据或半截表格就急着总结，极易在总结阶段顺手做“心算”算错百分比；
4. **前端难以可视化**：自由循环没有固定阶段，不好在界面上给用户展示清晰的“规划 → 检索 → 反思 → 计算 → 合成”进度条。

### 我们的解法：5 节点确定性骨架 + 条件反思回环（Plan-Execute-CRAG-Synthesize）

```mermaid
flowchart TD
    START([用户提问 Question]) --> N1["Node 1: understand_and_plan<br>EntityResolver 实体解析 (<1ms)<br>+ DeepSeek Planner 生成 JSON 执行计划"]
    N1 --> N2["Node 2: execute_tools<br>按 Plan 按需调度多源异构工具：<br>• 方法论 RAG (Milvus)<br>• 年报 Hybrid+Rerank (Milvus)<br>• 招聘热表与行业对标 (DuckDB 4ms)<br>• 空间分离与区域集群 (DuckDB)<br>• 949列宽表 Schema-Aware SQL"]
    N2 --> N3["Node 3: grade_and_verify<br>① 简单题高分快通道 (score≥0.85 直接放行)<br>② CRAG 反思评估证据充分性<br>③ 抽取出数学表达式交 AST 沙箱精确计算"]
    N3 -->|证据不足 AND retry_count < max_retries| N4["Node 4: rewrite_and_retry<br>改写年报检索词 + 扩大 recall_k=30<br>去重合并补全证据池 (retry_count += 1)"]
    N4 --> N3
    N3 -->|证据充分 OR 达到重试上限| N5["Node 5: synthesize_report<br>跨源口径核验 + STAR-V 规范合成<br>强制附带精确 [来源: ...] Citation 标签"]
    N5 --> END([输出 AgentResponse + 完整 Trace 轨迹])
```

---

## 2. LangGraph 核心概念小白拆解（对照 `src/company_agent/agent/`）

### 2.1 `AgentState`（共享黑板，`agent/state.py`）
- **通俗类比**：你可以把 `AgentState`（Python `TypedDict`）想象成手术室里挂在墙上的**“共享病历白板”**。
- 每个节点（Node）就是一个专科医生：进场读白板上已有的数据，做完自己的检查后，只需要返回**自己更新的那几个字段的字典**，LangGraph 会自动把新字段合并回白板，传给下一个节点！
- 我们的白板记录了：`question`、`resolved_companies`、`plan`、5 路证据池、`crag_grade`、`calc_results`、`citations`、`trace`、`total_tokens`、`final_answer`。

### 2.2 节点（Node）与条件边（Conditional Edge，`agent/graph.py`）
- **普通边（`add_edge`）**：固定流转，如 `START → understand_and_plan → execute_tools → grade_and_verify`。
- **条件边（`add_conditional_edges`）**：这就是 **Agentic（智能体化）** 的灵魂所在！在 `grade_and_verify` 完成后，路由函数 `_route_after_grade(state)` 会检查 4 个条件：
  ```python
  needs_retry = (
      not grade.get("is_sufficient", True)     # CRAG 判定证据不足
      and retry_count < max_retries            # 严格防死循环护栏（默认上限 1 次）
      and bool(plan.get("use_annual_report_rag"))
      and bool(grade.get("rewritten_annual_query"))
  )
  return "retry" if needs_retry else "synthesize"
  ```
  如果首轮年报召回撞上了目录页或没找到“前五名客户”，状态机就自动拐进 `rewrite_and_retry` 节点，用改写后的专业年报词扩大到 `recall_k=30` 二次补查，再回到 `grade_and_verify` 复检！

### 2.3 三个体现工业级水平的细节优化
1. **高置信度快通道（Fast-Path Optimization）**：
   - 当 Planner 判定为 `simple_lookup`、无需计算、且一阶段年报检索 Top-1 的 Cross-Encoder Sigmoid 分数 `>= 0.85` 时，`grade_and_verify` **直接零 LLM 调用放行**！实测直接省掉 1 次 API 往返（减少 ~1.5s 延迟和 ~800 Token）。
2. **数据边界硬护栏（防跨公司张冠李戴）**：
   - 在 `understand_and_plan` 中，如果 `EntityResolver` 识别出的目标公司不在 20 家 2019 年报覆盖名单内（`has_annual_report_2019 == False`），代码会强制将 `plan.use_annual_report_rag = False`，彻底杜绝大模型误去检索其他公司的年报！
3. **沙箱计算深度嵌入反思节点**：
   - `grade_and_verify` 在审查完结构化 SQL 与年报数字后，直接输出 `calculations: list[CalcSpec]`，由代码立刻调用 Phase 3 的 **Python AST 安全沙箱**算出全部比率、增速和 CAGR，把确凿结果塞给 `synthesize_report`。最终报告**零 LLM 心算**！

### 2.4 节点级流式输出（`stream_events()`）
- 依托 `self.graph.stream(init_state, stream_mode="updates")`，每执行完一个节点就立刻 `yield` 一次该节点的耗时、工具调用日志与中间状态——在 Phase 5 接上 FastAPI SSE 后，前端可以实时看到 Agent 一步步“思考 → 查库 → 反思 → 计算 → 生成报告”的炫酷动态过程！

---

## 3. Phase 4 真实验收与 DeepSeek 端到端多跳实测

### 3.1 确定性离线单元测试（`tests/test_phase4_agent.py`）
- 全仓库合并运行 `HF_HUB_OFFLINE=1 uv run pytest -v` → **22 / 22 全部通过，0 warnings**！
- 验证了：简单查找快通道跳过多余反思、CRAG 条件回环严格走出 `grade → rewrite_and_retry → grade → synthesize` 路径且执行 Python 沙箱计算（`ratio_pct` = `15.37%`）、`stream_events()` 节点流按序输出。

### 3.2 真实 DeepSeek API 端到端联调（`scripts/demo_phase4_agent.py`）
完整结果留档于 [phase4_live_agent_demo.json](file:///home/pc-9700x/projects/CompanyAgent/data/reports/phase4_live_agent_demo.json)：

1. **测试 1（年报定性查找）**：*“根据江化微（603078）2019年年报，介绍主要销售客户的客户集中度情况”*
   - 自动识别 `simple_lookup`，仅调年报 RAG（**8.24s**，0 次多余工具调用）；
   - 精准定位 `[江化微 2019年年报 PDF第18页]`（前五名客户合计 **20,331.43 万元**，占比 **41.47%**，关联方 **0%**），并自动结合 `[PDF第16页]` 全年营收 **49,042.95 万元**交叉印证口径！
2. **测试 2（5 源多跳商业决策分析）**：*“结合方法论、2019 年报、2019–2024 财务、研发与 AI 招聘及空间布局，评估中科创达（300496）创新扩张质量，精确计算 2019–2024 营收 CAGR 并给出商务合作建议”*
   - 全程仅 **19.17s**，一次性联动 **方法论库 + 年报库 + 949 列财务 SQL + 900 万招聘库 + 空间布局库 + 6 项 Python 沙箱计算**：
     - 沙箱精确算出 2019–2024 营收 CAGR = **`24.13%`**（18.27 亿 → 53.85 亿，增长 **2.95 倍**）、研发费用率 `15.37% → 19.09%`、净利率 `12.98% → 7.48%`；
     - 结合招聘数据（研发岗占比常年 >80% 显著领先行业 48%–63%，2023 年 AI/数字化岗达 33.52%）与空间布局（北京总部 + 上海/南京/西安/成都/深圳异地研发中心），输出结构化 Markdown 决策报告，每条论据均带精确 `[来源: ...]` 溯源标签！

---

## 4. 面试高频追问（Phase 4 专属高分话术）

### Q1：你的 Agentic RAG 为什么用 LangGraph Plan-Execute-CRAG 状态机，而不是直接用 LangChain 的 `AgentExecutor` / ReAct？
> **高分回答**：
> “我在设计时重点权衡了**可控性、延迟成本和防幻觉**：自由 ReAct 循环在多源工具场景下容易出现工具误调、死循环重试和 Token 失控。采用 LangGraph `StateGraph` 构建 5 节点受控状态机后：① Planner 一次性输出强类型 JSON 路由计划，简单查找只走单路年报 RAG + 高分快通道（省去反思 LLM 调用），复杂决策再 5 源并行/多步收集；② CRAG 反思节点通过条件边严格限制 `retry_count < max_retries`，既具备证据不足自动改写重检的能力，又彻底杜绝死循环；③ 所有数值计算在反思节点统一提取交由 AST 沙箱确定性执行，杜绝大模型心算；④ 每个节点天然产出结构化 Trace，方便接入 SSE 流式可视化和离线归因分析。”

### Q2：你们系统同时有 2019 年报（非结构化）和 1990–2025 财务面板（结构化），怎么解决跨源冲突和数据边界问题？
> **高分回答**：
> “做了三层保障：① **前置路由护栏**：`EntityResolver` 识别出目标公司后，若该公司不在 20 家 2019 年报范围内，系统直接禁用年报 RAG 防止张冠李戴；② **CRAG 跨源核验提示**：反思节点专门比对 2019 年报原文与 DuckDB 财务面板的单位口径（元 vs 万元）及潜在追溯调整；③ **STAR-V 合成规范**：强制模型在输出中明确声明数据时间边界，并为每条事实打上 `[来源: 年报页码 / DuckDB表名 / Python沙箱 / 方法论文献]` 精确标签。”
