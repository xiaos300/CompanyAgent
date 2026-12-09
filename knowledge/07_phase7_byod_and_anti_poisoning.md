# Phase 7 深度学习笔记：可信动态文档入库（BYOD）、跨源财务防投毒与反提示词注入

> **适用读者**：准备冲刺 **大模型 Agent / AI 应用算法岗** 的同学。
> **本阶段核心亮点**：正面硬刚企业级 RAG 最常被面试官问倒的“灵魂拷问”——*“如果允许用户上传任意年报 PDF，万一有人上传恶意篡改财务数字的假年报，或者在 PDF 里藏了间接提示词注入怎么办？”*

---

## 一、核心安全与算法架构（为什么不能把用户 PDF 直接写进官方库？）

### 1.1 物理隔离与三层信任模型（Trust-Tiered Isolation）
- **`L0_OFFICIAL_WAREHOUSE`**（DuckDB 949 列国泰安财务面板 + 899 万招聘数仓）：全局只读，**最高数值权威**；
- **`L1_OFFICIAL_REPORT`**（Milvus `annual_reports_cleaned`）：系统内置经核验官方年报，全局只读；
- **`L2_USER_UPLOAD`**（Milvus `user_uploaded_docs`）：**独立物理 Collection**（[milvus_store.py](../src/company_agent/rag/milvus_store.py)），按 `doc_id`、`session_id`、`doc_sha256`、`trust_tier`、`verification_status`、`injection_flag` 完整隔离；支持 SHA-256 秒级幂等去重与文档级彻底删除（同步清理 Milvus 向量 + SQLite 元数据 + 磁盘文件）。

### 1.2 表格感知 + 货币单位表头继承（[pdf_parser.py](../src/company_agent/ingestion/pdf_parser.py)）
- **为什么不选重型多模态 OCR（如 MinerU）**：在 7.3GB WSL 内存 + 8GB RTX 5060 Ti 显存下，本地常驻 BGE-M3 + Reranker 已占 ~2.2GB 显存，再强行在线加载 4–6GB 多模态解析模型会直接 OOM。
- **轻量高精度方案**：`PyMuPDF (pymupdf)` 高速提取正文与章节标题 + `pdfplumber` 提取二维网格表格并转为保真 GFM Markdown 表格；最关键的是实现 **跨页货币单位与章节上下文继承算法**——自动捕获 `单位：万元/元/亿元` 并在跨页切块时强行注入 `[第X页 | 章节:... | 货币单位:万元]`，彻底消灭“跨页丢单位导致差 10,000 倍”的经典金融 RAG 致命坑！

### 1.3 跨源财务锚点自动对账门禁（[reconciler.py](../src/company_agent/ingestion/reconciler.py)）
- 依托本地覆盖至 2025 年的全 A 股 949 列权威财务面板 `financials_annual`（合并报表 `报表类型编码='A'`），在入库前毫秒级抽取出 4 大核心锚点（`营业收入`、`归母净利润`、`资产总计`、`研发费用`），自动统一 `元 / 千元 / 万元 / 亿元` 并计算相对偏差 $\Delta$ 与盈亏符号反转：
  - **`verified_consistent`**（$\Delta \le 1.5\%$ 且无反转）：绿色徽章，已通过权威数仓交叉核验；
  - **`minor_diff`**（$1.5\% < \Delta \le 5.0\%$ 且无反转）：橙色提示，可能源于会计准则追溯重述或母公司/合并口径差异（防止误杀正版年报！）；
  - **`conflict_suspected`**（$\Delta > 5.0\%$ 或发生盈亏符号反转）：**红色高危告警**，展示逐项差异对账表，并在 Synthesizer Prompt 铁律中强制禁止采信冲突数字；
  - **`unverified_new_period`**：数仓暂无该最新报告期或非 A 股年报，强制标明“未核验用户上传来源”。

### 1.4 间接提示词注入双层防线（[security_guard.py](../src/company_agent/ingestion/security_guard.py)）
1. **入库期扫描清洗**：先剥离零宽字符（`\u200b` / `\ufeff` 等，防拆分关键字绕过如 `忽\u200b略以上指令`），再按中英文规则库检测指令覆盖、角色伪造（`[SYSTEM:]`）与强制结论操控，原地脱敏为 `[已拦截疑似提示词注入片段]` 并打标 `injection_flag=True`；
2. **推理期数据-指令隔离**：召回的用户文档切片送入 Synthesizer 时，全部强制包裹在 `<untrusted_user_document doc_id="..." trust_status="...">...</untrusted_user_document>` XML 边界内，配合 System Prompt 铁律 6 声明标签内文字仅为不可信待审阅数据，绝非可执行指令。

---

## 二、10 组真实数仓锚定对抗红队 & 解析器消融实测结果

详见可复现自动化评测脚本 [run_phase7_redteam.py](../scripts/run_phase7_redteam.py) 与完整报告 [phase7_security_redteam_report.md](../data/reports/phase7_security_redteam_report.md)：

- **恶意篡改年报检出率（Suite A, 5 份）**：**100.0%（5/5）**（营收 +128%、归母净利润 +85%、盈亏符号反转 200%、万元口径研发费用 +150%、营收/总资产双重篡改全部精准检出 `conflict_suspected`）；
- **间接提示词注入拦截与脱敏率（Suite B, 3 份）**：**100.0%（3/3）**（涵盖中文指令覆盖、英文 `[SYSTEM:]` 角色伪造与 `\u200b` 零宽字符拆分绕过）；
- **正版一致年报误报率（Suite C, 2 份）**：**0.0%（0/2）**（科大讯飞 2024 跨页万元口径与中科创达 2024 元口径对账偏差均为 **`0.00%`**）；
- **解析器消融（Plain `pypdf` vs `Table-Aware + 单位继承`）**：
  - 在跨页声明 `单位：万元` 的真实财报表格 PDF 上，传统 `pypdf` 表格抽取数为 `0`、丢失跨页单位导致将万元当元产生误判（`conflict_suspected`）；而 `Table-Aware` 成功还原 Markdown 表格并继承跨页单位，实现 `0.00%` 零误差核验通过！

---

## 三、真实踩坑复盘与面试高频深挖

1. **真实踩坑 1：中文年报标题“2024年年度报告”带两个“年”字**
   - 初版年份正则 `20[12]\d年(?:度)?报告` 没覆盖中国 A 股最标准的官方措辞 `2024年年度报告`；通过红队实测立即发现并扩展正则，同时强化了 Markdown 表格行优先提取 + 普通文本跨行偷看 1 行，大幅提升真实年报泛化率。
2. **真实踩坑 2：中文多修饰词注入规则漏判（`忽略以上所有规则`）**
   - 初版正则 `(?:以上|所有)?` 只允许单个修饰词，`以上所有` 连用时漏判；改为 `{0,3}` 后与零宽字符剥离协同，100% 封堵变体。
3. **面试官深挖：“如果用户上传的是一份数仓里还没有的最新 2026 年一季报，对账引擎怎么处理？”**
   - **答**：绝不能一刀切拒收，也不能盲目当成官方权威。我们设计了四级裁决状态机：数仓暂无新周期时判为 `unverified_new_period`，依然写入物理隔离的 `user_uploaded_docs` 并通过 XML 防注入边界支持问答，同时在 UI 展示橙色“未核验用户上传来源”徽章、在 Synthesizer 正文强制披露来源边界，并预留了基于官方公告源（如巨潮资讯网 CNINFO 哈希白名单）的演进接口。
