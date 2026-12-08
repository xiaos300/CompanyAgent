"""企业人才招聘、空间布局与财务快照高速分析工具集（L2 业务级注释）。

设计意图：
    对于高频、结构固定的商业分析查询（例如“某公司近 5 年研发招聘趋势与同行薪酬对标”、
    “某公司注册地/办公地分离情况与跨城人才辐射”），如果每次都靠 LLM 临时拼 SQL，
    既耗费 Token 又存在不稳定风险。本模块提供一组**参数化、毫秒级、零幻觉的 DuckDB 专用工具**，
    全部以 `read_only=True` 与 `memory_limit='2GB'` 运行，并附带可溯源 `citation` 字段。
"""

from __future__ import annotations

from typing import Any

import duckdb

from company_agent.config import Settings, get_settings


class EnterpriseAnalyticsTools:
    """基于 Phase 1 DuckDB 数仓的企业高频分析工具集合。"""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def _connect(self) -> duckdb.DuckDBPyConnection:
        conn = duckdb.connect(str(self.settings.paths.warehouse_path), read_only=True)
        conn.execute(f"SET memory_limit='{self.settings.duckdb.memory_limit}';")
        conn.execute(f"SET threads={self.settings.duckdb.threads};")
        return conn

    def get_recruitment_profile(
        self,
        stock_code: str,
        start_year: int = 2018,
        end_year: int = 2025,
    ) -> dict[str, Any]:
        """查询目标企业历年招聘扩张、研发/AI 岗位密度、薪酬竞争力与跨城布局（附同行业基准）。"""
        code = str(stock_code).strip().zfill(6)
        conn = self._connect()
        try:
            # 1. 从预聚合热表 recruitment_company_year 获取历年走势（~4ms）
            yearly_rows = conn.execute(
                """
                WITH comp AS (
                    SELECT
                        publish_year,
                        ANY_VALUE(stock_short_name) AS short_name,
                        ANY_VALUE(industry_name) AS industry_name,
                        SUM(total_postings) AS total_postings,
                        SUM(rd_postings) AS rd_postings,
                        SUM(ai_digital_postings) AS ai_digital_postings,
                        SUM(bachelor_plus_postings) AS bachelor_plus_postings,
                        SUM(master_plus_postings) AS master_plus_postings,
                        ROUND(
                            SUM(COALESCE(avg_monthly_salary, 0) * valid_salary_postings)
                            / NULLIF(SUM(valid_salary_postings), 0), 1
                        ) AS avg_monthly_salary,
                        MAX(distinct_work_cities) AS max_work_cities
                    FROM recruitment_company_year
                    WHERE stock_code = ? AND publish_year BETWEEN ? AND ?
                    GROUP BY publish_year
                )
                SELECT
                    c.publish_year,
                    c.short_name,
                    c.industry_name,
                    c.total_postings,
                    c.rd_postings,
                    ROUND(c.rd_postings::DOUBLE / NULLIF(c.total_postings, 0) * 100, 2) AS rd_pct,
                    c.ai_digital_postings,
                    ROUND(c.ai_digital_postings::DOUBLE / NULLIF(c.total_postings, 0) * 100, 2) AS ai_pct,
                    ROUND(c.bachelor_plus_postings::DOUBLE / NULLIF(c.total_postings, 0) * 100, 2) AS bachelor_plus_pct,
                    c.avg_monthly_salary,
                    i.rd_ratio * 100 AS industry_rd_pct,
                    i.ai_digital_ratio * 100 AS industry_ai_pct,
                    i.avg_monthly_salary AS industry_avg_salary
                FROM comp c
                LEFT JOIN recruitment_industry_year i
                  ON c.industry_name = i.industry_name AND c.publish_year = i.publish_year
                ORDER BY c.publish_year
                """,
                [code, start_year, end_year],
            ).fetchall()

            # 2. 按关系类型（母公司本身 vs 子公司 vs 联营企业）拆分组织扩张结构
            relation_rows = conn.execute(
                """
                SELECT relation_type, SUM(total_postings) AS postings, SUM(rd_postings) AS rd_postings
                FROM recruitment_company_year
                WHERE stock_code = ? AND publish_year BETWEEN ? AND ?
                GROUP BY relation_type
                ORDER BY postings DESC
                """,
                [code, start_year, end_year],
            ).fetchall()

            # 3. 从分区明细表提取 Top-10 招聘工作城市与实际有效月薪中位数（~20ms）
            city_rows = conn.execute(
                """
                SELECT
                    COALESCE(work_city, '未知') AS work_city,
                    COUNT(*) AS postings,
                    SUM(CASE WHEN is_rd_role THEN 1 ELSE 0 END) AS rd_postings,
                    ROUND(MEDIAN(monthly_salary_mid), 0) AS median_salary
                FROM recruitment_postings
                WHERE stock_code = ? AND publish_year BETWEEN ? AND ?
                GROUP BY COALESCE(work_city, '未知')
                ORDER BY postings DESC
                LIMIT 10
                """,
                [code, start_year, end_year],
            ).fetchall()
        finally:
            conn.close()

        yearly = [
            {
                "year": int(r[0]),
                "total_postings": int(r[3]),
                "rd_postings": int(r[4]),
                "rd_pct": float(r[5]) if r[5] is not None else None,
                "ai_digital_postings": int(r[6]),
                "ai_pct": float(r[7]) if r[7] is not None else None,
                "bachelor_plus_pct": float(r[8]) if r[8] is not None else None,
                "avg_monthly_salary": float(r[9]) if r[9] is not None else None,
                "industry_rd_pct": round(float(r[10]), 2) if r[10] is not None else None,
                "industry_ai_pct": round(float(r[11]), 2) if r[11] is not None else None,
                "industry_avg_salary": round(float(r[12]), 1) if r[12] is not None else None,
            }
            for r in yearly_rows
        ]

        return {
            "stock_code": code,
            "short_name": yearly_rows[0][1] if yearly_rows else None,
            "industry_name": yearly_rows[0][2] if yearly_rows else None,
            "year_range": f"{start_year}-{end_year}",
            "yearly_trend": yearly,
            "by_relation_type": [
                {"relation_type": r[0], "postings": int(r[1]), "rd_postings": int(r[2])}
                for r in relation_rows
            ],
            "top_work_cities": [
                {
                    "city": r[0],
                    "postings": int(r[1]),
                    "rd_postings": int(r[2]),
                    "median_salary": float(r[3]) if r[3] is not None else None,
                }
                for r in city_rows
            ],
            "citation": f"DuckDB(recruitment_company_year / recruitment_industry_year / recruitment_postings, stock_code='{code}', {start_year}-{end_year})",
        }

    def get_spatial_profile(self, stock_code: str) -> dict[str, Any]:
        """查询企业注册地与办公地空间分离特征、历史迁址轨迹与同省同行产业集聚度。"""
        code = str(stock_code).strip().zfill(6)
        conn = self._connect()
        try:
            master = conn.execute(
                """
                SELECT
                    stock_code, latest_short_name, industry_name, province, city,
                    reg_address, office_address, office_lon, office_lat,
                    reg_office_distance_km, is_reg_office_separated, addr_latest_year
                FROM company_master
                WHERE stock_code = ?
                """,
                [code],
            ).fetchone()

            if not master:
                return {"stock_code": code, "found": False, "error": f"未找到股票代码 {code} 的空间记录。"}

            # 统计历史上发生过的省市变更记录
            history = conn.execute(
                """
                SELECT
                    province, city,
                    MIN(stat_year) AS first_year,
                    MAX(stat_year) AS last_year,
                    ROUND(AVG(reg_office_distance_km), 2) AS avg_dist_km
                FROM company_addresses
                WHERE stock_code = ?
                GROUP BY province, city
                ORDER BY first_year
                """,
                [code],
            ).fetchall()

            # 同省同行业上市公司数量（区域产业集群指标）
            peers = conn.execute(
                """
                SELECT
                    COUNT(*) AS same_province_industry_peers,
                    LIST(latest_short_name ORDER BY fin_year_max DESC)[:8] AS sample_peers
                FROM company_master
                WHERE province = ? AND industry_name = ? AND stock_code <> ?
                """,
                [master[3], master[2], code],
            ).fetchone()
        finally:
            conn.close()

        return {
            "stock_code": code,
            "found": True,
            "short_name": master[1],
            "industry_name": master[2],
            "province": master[3],
            "city": master[4],
            "reg_address": master[5],
            "office_address": master[6],
            "office_coords": {"lon": master[7], "lat": master[8]},
            "reg_office_distance_km": master[9],
            "is_reg_office_separated": master[10],
            "addr_latest_year": master[11],
            "location_history": [
                {
                    "province": h[0],
                    "city": h[1],
                    "span": f"{h[2]}-{h[3]}",
                    "avg_reg_office_distance_km": h[4],
                }
                for h in history
            ],
            "regional_cluster": {
                "same_province_industry_peers": int(peers[0]) if peers else 0,
                "sample_peers": list(peers[1]) if (peers and peers[1]) else [],
            },
            "citation": f"DuckDB(company_addresses / company_master, stock_code='{code}')",
        }

    def get_financial_snapshot(
        self,
        stock_code: str,
        start_year: int = 2019,
        end_year: int = 2024,
        metrics: list[str] | None = None,
    ) -> dict[str, Any]:
        """查询目标企业核心合并财务指标多年趋势（严格白名单校验列名，防止 SQL 注入）。"""
        code = str(stock_code).strip().zfill(6)
        default_metrics = [
            "营业收入",
            "净利润",
            "研发费用",
            "净资产收益率A",
            "销售毛利率",
            "营业净利率",
            "资产负债率",
            "流动比率",
            "经营活动产生的现金流量净额",
        ]
        target_metrics = metrics or default_metrics

        conn = self._connect()
        try:
            # 用真实表字段白名单校验请求指标，杜绝列名注入或拼写报错
            valid_cols = {
                r[0] for r in conn.execute("DESCRIBE SELECT * FROM financials_annual").fetchall()
            }
            selected = [m for m in target_metrics if m in valid_cols]
            if not selected:
                return {"stock_code": code, "error": "请求的财务指标列均不存在于 financials_annual。"}

            metric_sql = ", ".join(f'"{c}"' for c in selected)
            rows = conn.execute(
                f"""
                SELECT report_year, "股票简称", COALESCE("行业名称1", "行业名称") AS industry_name, {metric_sql}
                FROM financials_annual
                WHERE stock_code = ?
                  AND report_year BETWEEN ? AND ?
                  AND ("报表类型编码" = 'A' OR "报表类型编码" IS NULL)
                ORDER BY report_year
                """,
                [code, start_year, end_year],
            ).fetchall()
        finally:
            conn.close()

        records = []
        for r in rows:
            item: dict[str, Any] = {"report_year": int(r[0]), "short_name": r[1], "industry_name": r[2]}
            for idx, col in enumerate(selected, start=3):
                val = r[idx]
                item[col] = round(float(val), 4) if val is not None else None
            records.append(item)

        return {
            "stock_code": code,
            "year_range": f"{start_year}-{end_year}",
            "metrics": selected,
            "rows": records,
            "citation": f"DuckDB(financials_annual, stock_code='{code}', 报表类型编码='A', {start_year}-{end_year})",
        }
