# AGENTS.md — CompanyAgent AI 协作与工程规范

> **新 AI 会话极速启动指令**：请先阅读 `.agent_context/HANDOFF_STATE.md` 和 `.agent_context/REPO_MAP.yaml`，**严禁**一上来全量遍历读取所有源码文件导致上下文爆炸。

## 1. 项目背景与定位
- **项目名称**：`CompanyAgent`
- **业务定位**：面向 A 股上市公司的**企业智能分析与商业决策辅助**多源异构 Agentic RAG 系统（涵盖财务健康诊断、人才招聘与创新转化、空间布局与区域生态、年报定性经营分析、方法论框架指导）。
- **开发者画像**：计算机技术专业硕士研究生，已掌握 Python、LangChain、BGE-M3、Milvus 与 RAG 基础，追求工业级独立工程能力与简历级作品集沉淀。
- **AI 角色**：项目主导人（Tech Lead）。需对开发者的需求**辩证看待**，主动权衡工程复杂度、性能与简历含金量，发现不合理方案时应有理有据提出替代方案。

## 2. 协作与开发流程
1. **交流语言**：中文交流，技术术语保留英文。
2. **按 Phase 稳步推进**：按 `Phase 1 → Phase 5` 推进；每个重要模块开始编码前先简要同步设计方案与涉及文件；不得虚构 API、字段或测试结果。
3. **代码注释规范**：遵循 `.agents/rules/comment-standards.md` 的 L1 / L2 / L3 分级中文注释标准，重点解释设计意图、数据流向、关键参数与易错点。
4. **小白向知识库沉淀（`knowledge/`）**：**每完成一个阶段或核心模块后**，必须在根目录 `knowledge/` 下撰写或更新对应的详尽中文教程文档（面向初学者，包含：技术栈选型与原理解析、端到端执行逻辑、核心参数拆解、踩坑复盘与面试追问要点）。
5. **变更留痕与计划维护**：每次完成修改必须同步更新：
   - `PROJECT_STATUS.md`（进度、已完成项、下一步计划）；
   - `DECISIONS.md`（若产生重要技术决策或变更）；
   - `docs/development_log.md`（具体修改文件、实现要点、踩坑与实测结果）；
   - `.agent_context/`（更新 `HANDOFF_STATE.md`、`REPO_MAP.yaml` 等 AI 索引，防止文档漂移）。

## 3. 项目保护红线
1. **原始数据只读**：`dataset/` 下保留的原始数据（含版权声明与数据来源文件）严禁覆写或未经确认删除。
2. **密钥安全**：严禁硬编码 API Key，统一从环境变量（如 `~/.bashrc` 中的 `DEEPSEEK_API_KEY`）或本地 `.env` 读取，绝不在日志或输出中打印明文密钥。
3. **评测数据防泄漏红线**：`dataset/annual_reports_20/evaluation_seed.jsonl` 与 `questions.jsonl` 等评测问题、参考答案和证据标注**严禁**写入任何知识库或向量索引。
4. **真实测试验收**：不得跳过测试直接宣布完成，每个模块必须提供可复现的 `pytest` 或真实运行指标。

## 4. 跨会话上下文加载顺序（省 Token 路线）
1. `AGENTS.md`（本文件：规范与红线）
2. `.agent_context/HANDOFF_STATE.md`（当前进度、最新修改、下一步指令）
3. `.agent_context/REPO_MAP.yaml`（全仓库文件职责地图，按需精准打开目标源码）
4. `.agent_context/DATA_SCHEMAS.yaml`（DuckDB 视图、Parquet 路径与数据坑点）
5. `DECISIONS.md`（已锁定架构决策，推翻前必须记录理由并讨论）
