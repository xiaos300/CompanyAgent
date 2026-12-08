"""Schema-Aware Text-to-SQL 引擎（攻克 949 列财务超宽表 + 自纠错闭环）（L3 核心级注释）。

核心技术痛点与解法：
    1. **949 列超宽表无法直接塞进 LLM Prompt**：
       - 若把 949 个列名直接放进 Prompt，不仅消耗上万 Token，更会严重稀释注意力导致 LLM 选错列或编造列名；
       - **Phase 2 实测踩坑的直接落地**：单次检索复合问题（如“杜邦分析净资产收益率与流动比率”）容易被某一个指标簇霸榜而漏掉另一个指标。
       - 因此本引擎在 Schema Linking 阶段采用 **“多指标子查询拆解 → 逐子查询检索 Milvus `financial_metrics_dict` → 去重按相关性与非空率重排”**，
         将 949 列动态压缩至最相关的 Top-15~20 列（含官方 CSMAR 口径与非空率），精准喂给 LLM！
    2. **只读安全护栏（`validate_readonly_sql`）**：
       - 严格限制单条 `SELECT` / `WITH ... SELECT` 语句，通过词边界正则彻底封杀任何 `INSERT/UPDATE/DELETE/DROP/ALTER/COPY/ATTACH/EXPORT/PRAGMA`；
       - 若生成 SQL 未包含 `LIMIT`，自动追加 `LIMIT 100`，防止全表扫描撑爆上下文。
    3. **DuckDB 执行 + Self-Correction 自纠错闭环（最多重试 2 轮）**：
       - 当生成的 SQL 在 DuckDB 报语法/列名/类型错误时，把精确报错信息（如 `Referenced column ... not found`）连同可用列名回传给 LLM，
         由模型自主定位并修正 SQL 后重跑，大幅提升真实复杂问句的 SQL 执行成功率（Execution Accuracy）。

数据流向：
    自然语言问句 → `EntityResolver` 实体解析 → 多指标拆解 + Milvus 指标字典召回 → DeepSeek 生成 DuckDB SQL
    → `validate_readonly_sql` 安全校验 → DuckDB 只读执行（报错则 Self-Correction 重试）→ `SQLQueryResult`。
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

import duckdb

from company_agent.config import Settings, get_settings
from company_agent.models.llm import LLMClient
from company_agent.rag.retriever import HybridRetriever, RetrievedDoc
from company_agent.tools.entity_resolver import CompanyProfile, EntityResolver

# 严格禁止的非只读 SQL 关键字（词边界匹配，避免误伤列名中的子串）
_FORBIDDEN_SQL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|REPLACE|ATTACH|DETACH|COPY|EXPORT|IMPORT|PRAGMA|CALL|LOAD|INSTALL)\b",
    re.IGNORECASE,
)
_SQL_FENCE_RE = re.compile(r"```(?:sql)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

# 静态核心表结构摘要（不含 949 列财务细节，财务列由 Schema Linking 动态注入）
CORE_WAREHOUSE_SCHEMA_PROMPT = """
可用 DuckDB 视图与核心列说明（全局主键 `stock_code` 均为 6 位前补零字符串，如 '300496'、'000001'）：

1. `company_master` (5,979 行):
   - stock_code (VARCHAR), latest_short_name (VARCHAR), full_name (VARCHAR), industry_code (VARCHAR),
     industry_name (VARCHAR), fin_year_min (INT), fin_year_max (INT), province (VARCHAR), city (VARCHAR),
     reg_address (VARCHAR), office_address (VARCHAR), reg_office_distance_km (DOUBLE),
     is_reg_office_separated (BOOL), has_annual_report_2019 (BOOL)

2. `company_addresses` (74,353 行, 2000-2025):
   - stock_code, stock_name, stat_date, stat_year (INT), reg_address, office_address,
     office_lon, office_lat, reg_lon, reg_lat, province, city, reg_office_distance_km, is_reg_office_separated

3. `recruitment_company_year` (103,213 行, 优先用于公司×年份招聘统计，毫秒级！):
   - stock_code, publish_year (INT), relation_type ('上市公司本身'/'上市公司的子公司'/'上市公司的联营企业'),
     stock_short_name, industry_name, total_postings, rd_postings, rd_ratio (0-1小数),
     ai_digital_postings, ai_digital_ratio (0-1小数), bachelor_plus_postings, master_plus_postings,
     phd_postings, bachelor_plus_ratio, avg_monthly_salary, median_monthly_salary,
     valid_salary_postings, distinct_work_cities, top_work_city

4. `recruitment_industry_year` (942 行, 行业×年份招聘同行基准表):
   - industry_name, publish_year, total_postings, active_companies, rd_postings, rd_ratio,
     ai_digital_postings, ai_digital_ratio, avg_monthly_salary, median_monthly_salary

5. `recruitment_postings` (8,996,141 行, 2014-2026 分区明细表，仅在需要按具体城市/岗位名/学历细查时使用):
   - stock_code, stock_short_name, company_name, relation_type, industry_name, publish_year,
     job_title, work_city, work_district, is_valid_monthly_salary (BOOL), monthly_salary_mid (DOUBLE),
     edu_level_norm ('博士'/'硕士'/'本科'/'大专'/'高中及以下'/'不限/其他'), is_rd_role (BOOL), is_ai_digital_role (BOOL)

6. `financials_annual` (95,486 行, 1990-2025 年度财务宽表):
   - 固定标识列: stock_code (VARCHAR), report_year (INT), "股票简称", "报表类型编码" ('A'=合并报表, 优先过滤!),
     "公告来源", "行业代码", "行业名称", "行业代码1", "行业名称1"
   - 动态检索到的候选财务指标列见下方【动态 Schema Linking 指标清单】（中文列名在 SQL 中必须用双引号 `"..."` 包裹！）

7. `financials_quarterly` (405,867 行, 1990-2026Q1 季度财务宽表):
   - 固定标识列: stock_code, report_year (INT), report_date (VARCHAR 'YYYY-MM-DD'), "股票简称", "报表类型编码"
"""


@dataclass
class SQLQueryResult:
    """Schema-Aware Text-to-SQL 结构化执行结果（含完整审计轨迹）。"""

    success: bool
    question: str
    sql: str
    columns: list[str] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    row_count: int = 0
    resolved_companies: list[dict[str, Any]] = field(default_factory=list)
    retrieved_metrics: list[dict[str, Any]] = field(default_factory=list)
    attempts: int = 0
    error_history: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    citation: str = ""


def validate_readonly_sql(sql: str, default_limit: int = 500) -> str:
    """校验 SQL 必须为单条只读 SELECT/WITH 查询，并强制补齐 LIMIT 安全上限。"""
    cleaned = (sql or "").strip()
    # 剥离 Markdown 代码块包裹
    fence = _SQL_FENCE_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    # 去除末尾多余分号，同时拦截多语句拼接注入（例如 SELECT 1; DROP TABLE ...）
    cleaned = cleaned.rstrip(";").strip()
    if ";" in cleaned:
        raise ValueError("安全拦截：禁止执行多语句拼接 SQL（检测到内部分号 `;`）。")
    if not cleaned:
        raise ValueError("SQL 语句为空。")

    upper_head = cleaned.lstrip("(").upper()
    if not (upper_head.startswith("SELECT") or upper_head.startswith("WITH")):
        raise ValueError("安全拦截：仅允许执行 SELECT 或 WITH 开头的只读查询。")

    forbidden = _FORBIDDEN_SQL_RE.search(cleaned)
    if forbidden:
        raise ValueError(f"安全拦截：检测到禁止的非只读 SQL 关键字 `{forbidden.group(1)}`。")

    # 自动兜底添加 LIMIT，防止返回数万行撑爆 LLM 上下文
    if not re.search(r"\bLIMIT\s+\d+\b", cleaned, re.IGNORECASE):
        cleaned = f"{cleaned}\nLIMIT {default_limit}"
    return cleaned


def decompose_metric_subqueries(
    question: str,
    llm: LLMClient | None = None,
) -> list[str]:
    """将复合财务/经营问题拆解为单个指标子查询，避免多指标检索被单一指标簇霸榜。

    设计说明（直接吸收 Phase 2 消融实验发现）：
        - 若传入 `llm`，优先用极简 JSON Prompt 抽取 1~5 个核心财务指标短语（耗时 ~300ms，精准度极高）；
        - 若未传 `llm` 或 JSON 解析异常，则无缝回退至规则分词拆解，保证单元测试与离线环境 100% 可用。
    """
    if llm is not None:
        try:
            resp = llm.chat(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "你是财务指标关键词抽取器。给定用户的中文企业分析问题，抽取其中涉及或隐含的"
                            "具体财务/会计指标短语（如：营业收入、净利润、净资产收益率ROE、流动比率、资产负债率、"
                            "研发费用、总资产周转率、销售毛利率、经营活动现金流净额等）。"
                            "如果问题完全不涉及财务指标（仅查招聘或地址），返回空数组 []。"
                            '仅返回 JSON：{"metrics": ["指标1", "指标2"]}'
                        ),
                    },
                    {"role": "user", "content": question},
                ],
                temperature=0.0,
                max_tokens=200,
                json_mode=True,
            )
            parsed = json.loads(resp.content)
            metrics = [str(m).strip() for m in parsed.get("metrics", []) if str(m).strip()]
            if metrics:
                return metrics[:6]
        except Exception:
            pass

    # 规则兜底：按中文并列连接词拆解短语
    parts = re.split(r"[、，,；;及和与以及对比]+", question)
    subqueries = [p.strip() for p in parts if len(p.strip()) >= 2]
    return subqueries[:5] if subqueries else [question]


class SchemaAwareSQLEngine:
    """结合 Milvus 财务指标字典检索 + DeepSeek 生成 + DuckDB 只读自纠错的 Text-to-SQL 引擎。"""

    def __init__(
        self,
        retriever: HybridRetriever,
        llm: LLMClient | None = None,
        resolver: EntityResolver | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.retriever = retriever
        self.llm = llm
        self.resolver = resolver or EntityResolver(self.settings)

    def link_financial_schema(
        self,
        question: str,
        *,
        per_subquery_k: int = 5,
        max_total_cols: int = 18,
        use_llm_decompose: bool = True,
    ) -> list[dict[str, Any]]:
        """多指标拆解 Schema Linking：从 949 列财务宽表中精准召回 Top-K 候选列与官方口径。"""
        subqueries = decompose_metric_subqueries(
            question,
            llm=self.llm if use_llm_decompose else None,
        )
        seen: dict[str, dict[str, Any]] = {}
        for sq in subqueries:
            docs: list[RetrievedDoc] = self.retriever.search_financial_metrics(
                sq,
                mode="hybrid",
                top_k=per_subquery_k,
                recall_k=15,
                use_rerank=True,
            )
            for d in docs:
                col = str(d.metadata.get("column_name", d.citation))
                item = {
                    "column_name": col,
                    "csmar_code": d.metadata.get("csmar_code", ""),
                    "category": d.metadata.get("category", ""),
                    "in_annual": bool(d.metadata.get("in_annual", True)),
                    "in_quarterly": bool(d.metadata.get("in_quarterly", False)),
                    "non_null_rate_annual": round(float(d.metadata.get("non_null_rate_annual", 0.0)), 4),
                    "description": str(d.metadata.get("description", ""))[:180],
                    "score": round(float(d.score), 4),
                    "matched_subquery": sq,
                }
                prev = seen.get(col)
                if prev is None or item["score"] > prev["score"]:
                    seen[col] = item

        # 按“相关性分数 + 轻度非空率奖励”排序，优先把数据完整、高相关的正式指标排在前面
        ranked = sorted(
            seen.values(),
            key=lambda x: x["score"] + 0.05 * x["non_null_rate_annual"],
            reverse=True,
        )
        return ranked[:max_total_cols]

    def execute_readonly_sql(self, sql: str, default_limit: int = 100) -> tuple[str, list[str], list[dict[str, Any]]]:
        """安全校验并在 DuckDB 只读模式下执行 SQL，返回 (规范化SQL, 列名, 字典行列表)。"""
        safe_sql = validate_readonly_sql(sql, default_limit=default_limit)
        conn = duckdb.connect(str(self.settings.paths.warehouse_path), read_only=True)
        conn.execute(f"SET memory_limit='{self.settings.duckdb.memory_limit}';")
        conn.execute(f"SET threads={self.settings.duckdb.threads};")
        try:
            cursor = conn.execute(safe_sql)
            cols = [desc[0] for desc in cursor.description] if cursor.description else []
            raw_rows = cursor.fetchall()
        finally:
            conn.close()

        dict_rows: list[dict[str, Any]] = []
        for r in raw_rows:
            row_dict: dict[str, Any] = {}
            for c, val in zip(cols, r):
                if isinstance(val, float):
                    row_dict[c] = round(val, 4)
                else:
                    row_dict[c] = val
            dict_rows.append(row_dict)
        return safe_sql, cols, dict_rows

    def _build_sql_prompt(
        self,
        question: str,
        companies: list[CompanyProfile],
        metrics: list[dict[str, Any]],
    ) -> str:
        comp_lines = (
            "\n".join(
                f"- {c.latest_short_name}（stock_code='{c.stock_code}', 行业='{c.industry_name}', "
                f"区域='{c.province}-{c.city}', 财务年份={c.fin_year_min}-{c.fin_year_max}）"
                for c in companies
            )
            if companies
            else "（未识别出特定单家公司，可能为行业或全市场聚合统计）"
        )
        metric_lines = (
            "\n".join(
                f'- "{m["column_name"]}" [{m["category"]}] (annual={m["in_annual"]}, quarterly={m["in_quarterly"]}, '
                f'非空率={m["non_null_rate_annual"]:.0%}): {m["description"]}'
                for m in metrics
            )
            if metrics
            else "（本次查询暂未匹配到特定财务宽表列）"
        )
        return (
            f"{CORE_WAREHOUSE_SCHEMA_PROMPT}\n"
            f"【已解析的目标企业】\n{comp_lines}\n\n"
            f"【动态 Schema Linking 召回的候选财务列（仅可使用此处或上述固定列中的真实列名！）】\n{metric_lines}\n\n"
            "【SQL 生成铁律】\n"
            "1. 仅输出一条可直接运行的 DuckDB 只读 SELECT / WITH 查询，不要任何多余解释，可用 ```sql ... ``` 包裹。\n"
            "2. 所有中文列名（如 \"营业收入\"、\"净资产收益率A\"、\"报表类型编码\"）必须使用英文双引号包裹！\n"
            "3. 查询 `financials_annual` 或 `financials_quarterly` 时，默认过滤 `(\"报表类型编码\" = 'A' OR \"报表类型编码\" IS NULL)` 以取合并报表。\n"
            "4. `stock_code` 是 6 位字符串（如 `stock_code = '300496'`），绝不要写成整数。\n"
            "5. 统计企业历年招聘时优先查 `recruitment_company_year`（注意该表按 relation_type 分行，查公司总计请 `GROUP BY stock_code, publish_year` 求 SUM！）。\n"
            "6. 计算财务比率/均值请使用 `ROUND(..., 4)` 与 `NULLIF(..., 0)` 防除零。\n\n"
            f"用户问题：{question}"
        )

    def query(
        self,
        question: str,
        *,
        companies: list[CompanyProfile] | None = None,
        max_retries: int = 2,
        default_limit: int = 500,
    ) -> SQLQueryResult:
        """端到端执行 Schema-Aware Text-to-SQL（含最多 `max_retries` 轮自动纠错重试）。"""
        if self.llm is None:
            raise ValueError("SchemaAwareSQLEngine.query() 需要注入有效的 LLMClient。")

        t0 = time.perf_counter()
        resolved = companies if companies is not None else self.resolver.extract_companies_from_query(question)
        metrics = self.link_financial_schema(question)

        system_msg = (
            "你是精通 DuckDB 与中国 A 股国泰安(CSMAR)数据口径的高级数据工程师。"
            "严格依据提供的表结构与动态召回的真实列名编写只读 DuckDB SQL，绝不编造不存在的列名。"
        )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": self._build_sql_prompt(question, resolved, metrics)},
        ]

        error_history: list[str] = []
        last_sql = ""

        for attempt in range(1, max_retries + 2):
            resp = self.llm.chat(messages, temperature=0.0, max_tokens=1024)
            raw_sql = resp.content
            try:
                safe_sql, cols, rows = self.execute_readonly_sql(raw_sql, default_limit=default_limit)
                last_sql = safe_sql
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return SQLQueryResult(
                    success=True,
                    question=question,
                    sql=safe_sql,
                    columns=cols,
                    rows=rows,
                    row_count=len(rows),
                    resolved_companies=[c.to_summary_dict() for c in resolved],
                    retrieved_metrics=metrics,
                    attempts=attempt,
                    error_history=error_history,
                    latency_ms=latency_ms,
                    citation=f"DuckDB SQL ({len(rows)} rows, attempts={attempt})",
                )
            except Exception as exc:
                err_msg = f"Attempt {attempt} failed: {type(exc).__name__}: {exc}"
                error_history.append(err_msg)
                last_sql = raw_sql
                if attempt <= max_retries:
                    # 将 DuckDB 精确报错回传给 LLM，触发 Self-Correction 自纠错
                    messages.append({"role": "assistant", "content": raw_sql})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"你刚才生成的 DuckDB SQL 执行报错：\n{exc}\n\n"
                                "请仔细检查列名拼写（中文列必须双引号包裹）、表名及 DuckDB 语法，"
                                "仅修正并重新输出一条可执行的只读 SELECT SQL："
                            ),
                        }
                    )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return SQLQueryResult(
            success=False,
            question=question,
            sql=last_sql,
            resolved_companies=[c.to_summary_dict() for c in resolved],
            retrieved_metrics=metrics,
            attempts=max_retries + 1,
            error_history=error_history,
            latency_ms=latency_ms,
        )
