# DECISIONS.md — 架构与技术决策记录（ADR）

> 记录 `CompanyAgent` 所有已确认的核心工程与架构决策。如需变更，必须新增变更条目说明理由。

---

## DEC-001：项目业务定位为“企业智能分析与商业决策辅助”
- **日期**：2026-12-07 | **状态**：已确认
- **决策**：不局限于狭义“金融投研”，定位为**面向 A 股上市公司的企业智能分析与商业决策辅助多源异构 Agentic RAG 系统**，覆盖财务健康诊断、人才战略与研发创新、空间布局与区域生态、年报定性经营分析及方法论框架指导。
- **理由**：更贴合互联网、B2B SaaS、咨询、企业 AI 及金融科技等更广泛的 RAG / Agent 招聘岗位需求，且能自然串联手头 4 大数据源 + 学术方法论库。

## DEC-002：有选择地清理广告与无关杂项，严格保留版权与数据来源
- **日期**：2026-12-07 | **状态**：已确认
- **决策**：删除明确广告（打印广告图、31 页马克数据目录 PDF）和无关回归遗留包（12 个 `empirical-*.zip`），以及招聘明细文本中内嵌的 164 万条采集水印；完整保留所有 `版权声明.pdf`、`数据来源：国泰安.txt`、`SOURCE_README.md` 及原始数据文件。
- **理由**：保证知识库与数仓纯净度，同时满足数据溯源与合规性要求。

## DEC-003：千万级招聘数据采用“分年流式批处理 + DuckDB 冷热分层”，全量保留不进向量库
- **日期**：2026-12-07 | **状态**：已确认（Tech Lead 拍板，待有异议再议）
- **决策**：
  1. 从 3.75 GB RAR5 压缩包中**仅按年单文件提取 `.csv`**（跳过 32.4 GB 冗余 `.dta`），单年流式转 ZSTD 分区 Parquet 后立即删除临时 CSV，配合 DuckDB `memory_limit=2GB` + 溢写目录，在 7.3 GB 内存环境下实现零 OOM。
  2. 全量保留清洗后的 **8,996,141 条**招聘记录在 DuckDB（仅占 2.3 GB，查询 4~21 ms），并预计算 `recruitment_company_year`（10.3 万行）和 `recruitment_industry_year`（942 行）聚合表；**绝不**将 900 万条明细全量向量化。
- **理由**：兼顾毫秒级查询性能、全 A 股 5,643 家同行基准对标能力与简历核心架构亮点（SQL 数仓与向量库冷热分层）。

## DEC-004：多提供商可插拔模型抽象（LLM 云端优先 DeepSeek，Embedding/Reranker 本地 GPU 优先）
- **日期**：2026-12-07 | **状态**：已确认
- **决策**：
  - LLM 默认接入 **DeepSeek 云端 API**（直接读取 `~/.bashrc` 中的 `DEEPSEEK_API_KEY`），通过 OpenAI-Compatible 工厂配置支持一键扩展 Qwen / OpenAI / SiliconFlow / Ollama。
  - Embedding（`BAAI/bge-m3`）与 Reranker（`BAAI/bge-reranker-v2-m3`）默认在本地 **RTX 5060 Ti 8GB** 部署，并支持通过 `configs/settings.yaml` / 环境变量无痛切换至云端 API。

## DEC-005：向量数据库选用 Milvus（本地 Milvus Lite 模式，无缝兼容分布式 Milvus）
- **日期**：2026-12-07 | **状态**：已确认
- **决策**：使用 **Milvus（`pymilvus` + Milvus Lite 本地持久化）** 存储双向量知识库（年报事实库 + 商业分析方法论库）及财务指标字典索引，原生利用 BGE-M3 的 Dense + Sparse 混合向量与 Milvus Hybrid Search + RRF；模型权重通过直连 HuggingFace 拉取（优先复用本地 `~/.cache/huggingface` 缓存）。
- **理由**：与开发者在 `IndustryAgent` 已学技术栈完全一致、学习复利高；无需额外 Docker 即可本地持久化运行；国内 RAG/Agent 岗位面试认可度最高。
- **工程权衡**：BGE-M3 本地推理直接基于 `transformers` + 官方 `sparse_linear.pt` 权重实现（与 `FlagEmbedding` 数学完全等价），避免 `FlagEmbedding` 重依赖冲突并精细控制 8GB RTX 5060 Ti 显存。

## DEC-006：引入“商业分析方法论知识库”作为独立数据源
- **日期**：2026-12-07 | **状态**：已确认
- **决策**：将 3 篇经管顶刊实证论文（51 页）+ 5 份结构化商业决策分析框架整合至 `data/knowledge/methodology/`，在向量库中建立独立 Collection，用于指导 Agent 开展“理论框架拆解 + 多源数据实证验证”的深度分析。

## DEC-007：评测数据防泄漏隔离与 Python 3.11 + `uv` 环境规范
- **日期**：2026-12-07 | **状态**：已确认
- **决策**：锁定 Python 3.11（`3.11.18`）+ `uv` 管理依赖；`evaluation_seed.jsonl` 与 `questions.jsonl` 严禁进入知识库或向量索引，仅供评测模块读取。

## DEC-008：设立 `.agent_context/` 精简 AI 索引与 `knowledge/` 小白向学习笔记库
- **日期**：2026-12-07 | **状态**：已确认
- **决策**：
  - `.agent_context/` 使用高密度 YAML/精简 Markdown 为后续 AI 提供全仓库映射与数仓 Schema，避免上下文爆炸；
  - `knowledge/` 面向初学者详细讲解每个模块的技术选型、执行逻辑、踩坑与面试问答（采用“原理+数据流+核心片段+Trade-off”结构，不整篇粘贴易过期源码）。

## DEC-009：V2 演进路线图与三项核心架构决策（面向大模型 Agent / AI 应用算法岗）
- **日期**：2026-12-08 | **状态**：已确认（经 V2 架构与风险对抗分析报告评审通过）
- **决策**：
  1. **分阶段路线**：按 `Phase 6（SQLite 持久化 + Node 2 线程安全真并发提速 + 反馈/可观测性闭环）→ Phase 7（可信动态 PDF 上传 BYOD + 跨源财务自动对账防投毒 + 间接提示词注入防御 + 红队评测）→ Phase 8（Deep Research LangGraph 并行多专家尽调 + HITL 断点恢复 + 反方矛盾审计 Critic + 自包含报告导出）` 稳步推进。
  2. **PDF 表格解析选型（7.3GB RAM + 8GB VRAM 约束）**：选用 `PyMuPDF + pdfplumber` 轻量表格感知 + 单位表头继承（零显存冲突，并与 `pypdf` 做可控消融实验），避免重型多模态本地模型引发 OOM。
  3. **Deep Research 报告导出格式**：输出自包含交互式单文件 HTML（内嵌真实可交互 ECharts 图表 + 打印友好排版，可直接浏览器打印为 PDF）+ Markdown 源码。
