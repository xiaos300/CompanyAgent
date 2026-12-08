# Phase 3 深度教学笔记：攻克 949 列宽表的 Schema-Aware Text-to-SQL 与企业工具层（面向初学者）

> **阅读目标**：读完本文档后，你会彻底掌握 Agentic RAG 里最硬核、面试最常被深挖的 **结构化工具层**：怎么解决 949 列超宽表的 Text-to-SQL？怎么防止 LLM 生成删库 SQL 或在 Python 计算里触发代码注入？为什么高频查询要做专用工具而不是事事靠 LLM 临时写 SQL？

---

## 1. Phase 3 工具层全景：给未来 Agent 装上 4 把“精准手术刀”

```mermaid
flowchart TD
    Q["用户自然语言问题<br>如：对比中科创达与同花顺2019-2024的研发招聘与ROE"] --> ER["工具 1：EntityResolver<br>实体消歧与别名归一化<br>（内存哈希 <1ms，零LLM消耗）"]
    ER -->|中科创达→300496 / 同花顺→300033| Route{"任务类型"}

    Route -->|高频固定画像| AT["工具 2：EnterpriseAnalyticsTools<br>参数化只读 DuckDB 工具<br>（招聘趋势4ms / 空间集群 / 财务快照）"]
    Route -->|开放复杂结构化查询| SQL["工具 3：SchemaAwareSQLEngine<br>① 多指标子查询拆解<br>② Milvus 召回949列中Top-18列<br>③ DeepSeek 生成只读SQL<br>④ 安全护栏 + DuckDB 报错自纠错"]
    Route -->|数值比率/增速/CAGR/杜邦| PY["工具 4：Python AST 安全计算沙箱<br>白名单 AST 求值，杜绝LLM心算与RCE"]

    AT & SQL & PY --> OUT["带可溯源 Citation 的结构化事实"]
```

---

## 2. 四大核心模块原理解析

### 2.1 企业实体消歧（`tools/entity_resolver.py`）
- **为什么不能直接把用户输入的公司名塞进 SQL `WHERE`？**
  - 用户可能输入代码 `300496`、简称 `中科创达`、全称 `中科创达软件股份有限公司`，甚至历史曾用名 `深发展A`（现在叫 `平安银行`，代码 `000001`）！如果直接写 `WHERE 股票简称 = '深发展A'`，2012 年之后的数据全查不到。
- **我们的做法**：
  - 启动时将 DuckDB `company_master`（5,979 家）和 `company_aliases`（16,128 条别名）加载到内存字典（耗时 < 50ms）；
  - 采用 **4 级匹配策略**：6 位精确代码 → 精确别名哈希 → 去后缀（股份有限公司/集团）匹配 → 子串模糊匹配；
  - 对自由问句采用 **“最长别名优先 + 消费掩码”** 扫描，防止“安科瑞电气股份有限公司”同时重复匹配出“安科瑞”，也屏蔽了“人工智能/新能源”等容易误触发的通用词。

### 2.2 攻克 949 列超宽表：Schema-Aware Text-to-SQL（`tools/sql_engine.py`）
这是 Phase 3 简历含金量最高的核心模块！把整个闭环拆解成 4 步：

1. **Step 1：多指标子查询拆解（直接源自 Phase 2 消融实验踩坑！）**
   - 在 Phase 2 抽检时我们发现：如果把 `"查询营业收入、净利润、研发费用、净资产收益率和资产负债率"` 整句扔去检索 950 条指标字典，Top-5 会被某一个热门指标簇霸榜，漏掉其他指标。
   - **解法**：先用极简 JSON Prompt（或离线规则兜底）把复合问句拆解为 `["营业收入", "净利润", "研发费用", "净资产收益率", "资产负债率"]` 5 个子查询，**分别检索 Milvus `financial_metrics_dict`**，再合并去重，按 `相关性得分 + 0.05 × 年度非空率` 排序取 Top-18 列（附带官方 CSMAR 公式与非空率）。
   - **效果**：949 列 → 精准压缩到 18 列，Token 消耗降低 **95% 以上**，实测 DeepSeek 一次性选对全部 5 个精确列名！
2. **Step 2：Schema-Grounded DuckDB SQL 生成**
   - 在 Prompt 中把已解析的 `stock_code`、固定核心表（`recruitment_company_year` 等）和刚才动态召回的 Top-18 财务列一并喂给 DeepSeek，并写明 6 条 DuckDB 铁律（中文列必须英文双引号包裹、优先过滤合并报表 `报表类型编码 = 'A'`、加 `NULLIF` 防除零）。
3. **Step 3：只读安全护栏（`validate_readonly_sql`）**
   - 永远不要盲目信任大模型生成的 SQL！执行前必须经过 4 道安检：
     - 剥离 Markdown 代码块标记；
     - 拦截内部 `;`（防止 `SELECT 1; DROP TABLE ...` 多语句注入）；
     - 必须以 `SELECT` 或 `WITH` 开头，词边界正则封杀 `DROP/DELETE/UPDATE/INSERT/COPY/ATTACH/PRAGMA` 等 17 个危险关键字；
     - 自动追加 `LIMIT 100`，防止意外返回几百万行把上下文撑爆。
4. **Step 4：Self-Correction 自纠错闭环（最多重试 2 轮）**
   - DuckDB 执行若报错（如列名拼错报 `BinderException`、类型转换错），立刻把**精确错误堆栈**拼回对话历史发给 DeepSeek 自我修正并重跑，大幅提升真实复杂问句的 SQL 执行成功率！

### 2.3 受限 AST 安全计算沙箱（`tools/python_sandbox.py`）
- **为什么既不能让 LLM 心算，也不能用 Python 内置 `eval()`？**
  - LLM 心算多位数除法、CAGR（复合年均增长率）极易出错；
  - 但如果你直接对 LLM 生成的字符串执行 `eval(expr)`，哪怕清空 `__builtins__`，攻击者依然可以通过 `().__class__.__bases__[0].__subclasses__()` 属性链逃逸拿到 `os.system` 实现远程代码执行（RCE），或者用 `9 ** 999999` 把 CPU 跑死（DoS）！
- **工业级安全解法**：
  - 使用 Python 标准库 `ast.parse(expr, mode="eval")` 把表达式变成抽象语法树，手写白名单递归求值器 `_eval_node()`：
    - **完全禁止 `ast.Attribute`（点号属性访问）**，从语法层彻底封死对象逃逸；
    - **限制幂运算指数 `<= 100`、表达式长度 `<= 1000`、嵌套深度 `<= 40`**；
    - 内置 6 个企业分析高频函数：`yoy_growth`（同比）、`cagr`（复合年化）、`safe_div`（防除零）、`ratio_pct`（占比）、`dupont_roe`（杜邦三因子）、`percentile_rank`（同行分位排名）。

### 2.4 为什么还要单独写 `EnterpriseAnalyticsTools`（参数化专用工具）？
- **架构权衡**：Text-to-SQL 灵活但有 2~10 秒 LLM 延迟和偶发口径波动；而“查某公司近 5 年招聘与行业对标”“查注册/办公分离与同省产业集群”是企业智能分析的**最高频固定场景**。
- 为高频场景提供参数化只读 DuckDB 工具，**0 LLM Token 消耗、4~25 ms 返回、口径 100% 确定**；开放长尾问题再交给 `SchemaAwareSQLEngine` 兜底——这就是真实线上 Agent 系统的 **“专用工具优先 + 通用 Text-to-SQL 兜底”** 最佳实践！

---

## 3. 真实联调与验收结果（100% 实测，无虚构）

### 3.1 单元测试验收（`tests/test_phase3_tools.py`）
- 与 Phase 1、Phase 2 合并运行：`HF_HUB_OFFLINE=1 uv run pytest -v` → **19 passed, 0 warnings**！
- 红队安全测试验证：`__import__('os')`、`().__class__.__bases__`、`open('/etc/passwd')`、`9**999999`、`DROP TABLE`、`SELECT 1; DROP ...`、`COPY ... TO` **100% 被拦截**；
- Mock 自纠错测试验证：第 1 轮故意输出错误列名 → DuckDB 报 `BinderException` → 第 2 轮自动修正并成功返回真实数据（`attempts=2`）。

### 3.2 DeepSeek API 真实端到端联调（`scripts/demo_phase3_deepseek.py`）
3 道覆盖“949 列财务宽表 / 多公司招聘加权对标 / 空间分离排名”的真实难题，**全部 1 次通过（3/3 = 100%，`attempts=1`）**：
1. **949 列财务宽表多指标查询**（中科创达 2019–2024 营收/净利/研发费用/ROE/资产负债率）：精准命中全部 5 个中文列并过滤合并报表 `报表类型编码='A'`，返回 6 年完整面板（例如 2019 营收 18.27 亿、研发费用 2.81 亿、ROE 12.40%）。
2. **多公司招聘对比**（中科创达 vs 同花顺 2019–2024）：自动解析双公司代码 `('300496', '300033')`，并主动写出按 `valid_salary_postings` 加权的平均月薪 `WITH` CTE，耗时仅 **2.21s**！
3. **空间布局诊断**（广东省注册-办公分离最远 Top-5）：精准找出华铁股份（1988 km）、神州数码（1960 km）、中信证券（1950 km，注册深圳、办公北京）等典型案例，耗时 **2.51s**！

---

## 4. 面试高频追问（Phase 3 专属高分话术）

### Q1：你的财务表有 949 列，Text-to-SQL 怎么避免超长上下文和选错列？
> **高分回答**：
> “我设计了 **Schema-Aware Text-to-SQL（多指标拆解 + 向量字典选列 + 自纠错闭环）**。首先把国泰安 18 份字段说明整合为 950 条带公式口径与年度非空率的指标字典写入 Milvus；线上查询时，针对复合多指标问题先做子查询拆解（避免单一指标簇霸榜漏列），分别做 BGE-M3 Hybrid + Rerank 召回，将 949 列动态压缩到 Top-18 候选列再喂给 DeepSeek 生成 DuckDB 只读 SQL；如果 DuckDB 执行报错，则将精确报错反馈给 LLM 触发最多 2 轮 Self-Correction。实测在跨财务/招聘/空间的 3 类复杂测试中一次执行准确率达到 100%。”

### Q2：Agent 里调用 Python 计算和执行 SQL，你是怎么防注入和保证安全的？
> **高分回答**：
> “做了双层强隔离：① **SQL 层**：DuckDB 强制 `read_only=True` 打开并设 `memory_limit='2GB'`，执行前经过只读白名单校验（禁止分号多语句、封杀 17 个 DDL/DML/COPY/PRAGMA 关键字、强制补齐 `LIMIT 100`）；② **Python 计算层**：绝不使用裸 `eval()`，而是用 `ast.parse(..., mode='eval')` 实现白名单 AST 递归求值器，彻底封杀 `ast.Attribute` 防止对象链逃逸，并限制指数和嵌套深度防 DoS。”
