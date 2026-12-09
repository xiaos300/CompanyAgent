"""跨源财务锚点自动对账引擎（防数据投毒 / 防篡改年报核心门禁）（L3 核心级注释）。

核心算法思路（CompanyAgent 独有防御护城河）：
    用户上传一份声称是某上市公司某年度的 PDF 年报/研报时，系统绝不盲目信任，而是依托本地
    **949 列国泰安权威财务面板（`financials_annual`, 覆盖 1990–2025）** 执行毫秒级自动财务勾稽核验：
    1. **目标主体与报告期识别**：优先采用用户指定值，否则从 PDF 前几页与文件名自动抽取 `stock_code` 与 `report_year`；
    2. **核心财务锚点抽取与单位归一化**：从文本与 Markdown 表格中抽取 4 大核心锚点指标
       （`营业收入`、`归母净利润/净利润`、`资产总计`、`研发费用`），自动识别 `元 / 千元 / 万元 / 亿元` 并统一折算为人民币**元**；
    3. **四级可信度裁决（兼顾防篡改与防追溯重述误报）**：
       - `verified_consistent`（绿色）：≥1 项核心锚点命中官方数仓，且全部偏差 `<= 1.5%`、无盈亏符号反转；
       - `minor_diff`（橙色）：存在 `1.5% < 偏差 <= 5.0%` 且无符号反转（提示可能存在追溯重述或母公司/合并口径差异）；
       - `conflict_suspected`（红色高危告警！）：任一核心指标偏差 `> 5.0%` 或发生盈亏符号反转（如 233 亿篡改为 533 亿，或亏转盈）；
       - `unverified_new_period`（橙色提示）：数仓尚未收录该报告期或未识别出可对账的 A 股财务锚点（强制打标未核验）。
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

import duckdb

from company_agent.config import Settings, get_settings
from company_agent.ingestion.pdf_parser import ParsedPDFDocument
from company_agent.tools.entity_resolver import EntityResolver

# 货币单位折算为“元”的乘数
_UNIT_MULTIPLIERS: dict[str, float] = {
    "元": 1.0,
    "千元": 1e3,
    "万元": 1e4,
    "百万元": 1e6,
    "亿元": 1e8,
}

# 核心财务锚点（显示名 -> DuckDB financials_annual 候选列名 + PDF 匹配正则前缀）
_ANCHOR_SPECS: list[tuple[str, list[str], list[str]]] = [
    (
        "营业收入",
        ["营业收入"],
        [r"营业(?:总)?收入"],
    ),
    (
        "归母净利润",
        ["归属于母公司所有者的净利润", "净利润"],
        [r"归属于上市公司股东的净利润", r"归属于母公司所有者的净利润", r"净利润"],
    ),
    (
        "资产总计",
        ["资产总计"],
        [r"(?:总资产|资产总计)"],
    ),
    (
        "研发费用",
        ["研发费用"],
        [r"研发(?:费用|投入金额|支出)"],
    ),
]

# 匹配带可选负号、千分位逗号、小数与可选单位的数字
_NUM_WITH_UNIT_RE = re.compile(
    r"([\-−]?\d{1,3}(?:,\d{3})*(?:\.\d+)?|[\-−]?\d+(?:\.\d+)?)\s*(亿元|万元|千元|百万元|元)?"
)
_YEAR_RE = re.compile(r"(20[12]\d)\s*(?:年年度报告|年度报告|年报告|年年报|年报|年财报|年财务报告)")


@dataclass
class MetricCheck:
    metric_name: str
    pdf_value_yuan: float | None
    official_value_yuan: float | None
    deviation_pct: float | None
    sign_flipped: bool
    status: str  # verified | minor_diff | conflict | missing_official | not_found
    raw_excerpt: str = ""
    unit_applied: str = "元"


@dataclass
class ReconciliationReport:
    verification_status: str  # verified_consistent | minor_diff | conflict_suspected | unverified_new_period
    stock_code: str | None
    company_name: str | None
    report_year: int | None
    matched_metrics: int
    conflict_count: int
    max_deviation_pct: float | None
    summary: str
    checks: list[MetricCheck] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "verification_status": self.verification_status,
            "stock_code": self.stock_code,
            "company_name": self.company_name,
            "report_year": self.report_year,
            "matched_metrics": self.matched_metrics,
            "conflict_count": self.conflict_count,
            "max_deviation_pct": self.max_deviation_pct,
            "summary": self.summary,
            "checks": [asdict(c) for c in self.checks],
        }


def _parse_number_to_yuan(num_str: str, inline_unit: str | None, default_unit: str) -> tuple[float, str]:
    clean_num = num_str.replace(",", "").replace("−", "-")
    val = float(clean_num)
    effective_unit = inline_unit or default_unit or "元"
    mult = _UNIT_MULTIPLIERS.get(effective_unit, 1.0)
    return val * mult, effective_unit


def _extract_anchor_from_text(
    text: str,
    label_patterns: list[str],
    default_unit: str,
) -> tuple[float | None, str, str]:
    """从单页 Markdown 表格行（最高优先）或普通文本行提取目标财务指标的本期数值。"""
    lines = text.splitlines()
    # 优先扫描结构化 Markdown 表格行（行列严格对齐），再回退普通文本行（支持标签与数值分两行换行）
    table_indices = [idx for idx, ln in enumerate(lines) if ln.strip().startswith("|") and "---" not in ln]
    plain_indices = [idx for idx, ln in enumerate(lines) if not ln.strip().startswith("|")]
    ordered_indices = table_indices + plain_indices

    for pat_str in label_patterns:
        pat = re.compile(pat_str)
        for idx in ordered_indices:
            line = lines[idx]
            if not pat.search(line):
                continue
            # 排除百分比增长率行（如“营业收入同比增长率”）以免错把百分比当金额
            if "|" in line and len(line.split("|")) > 2:
                first_cell = line.split("|")[1].strip()
                if any(skip in first_cell for skip in ("增长", "同比", "占比", "比率", "率")):
                    continue
            elif any(skip in line for skip in ("增长", "同比", "占比", "比率", "率(", "率（", "%")):
                continue

            m = pat.search(line)
            if not m:
                continue
            after = line[m.end() :]
            if "|" in after:
                cells = [c.strip() for c in after.split("|") if c.strip()]
                candidate_str = cells[0] if cells else after
            else:
                candidate_str = after.strip()
                # 若普通文本中标签单独占一行、数值在下一行，自动向下偷看 1 行
                if not _NUM_WITH_UNIT_RE.search(candidate_str) and idx + 1 < len(lines):
                    candidate_str = lines[idx + 1].strip()

            nm = _NUM_WITH_UNIT_RE.search(candidate_str)
            if not nm:
                continue
            raw_num, inline_unit = nm.group(1), nm.group(2)
            try:
                num_f = float(raw_num.replace(",", "").replace("−", "-"))
            except ValueError:
                continue
            if inline_unit is None and "." not in raw_num and 1990 <= num_f <= 2030:
                continue

            val_yuan, used_unit = _parse_number_to_yuan(raw_num, inline_unit, default_unit)
            return val_yuan, used_unit, line.strip()[:140]
    return None, default_unit, ""


class FinancialReconciler:
    """依托本地 DuckDB `financials_annual` 的跨源财务自动对账校验器。"""

    def __init__(
        self,
        resolver: EntityResolver | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.resolver = resolver or EntityResolver(self.settings)

    def _detect_company_and_year(
        self,
        doc: ParsedPDFDocument,
        stock_code_hint: str | None = None,
        report_year_hint: int | None = None,
    ) -> tuple[str | None, str | None, int | None]:
        """自动识别 PDF 对应的上市公司股票代码与报告年份。"""
        code: str | None = None
        name: str | None = None
        if stock_code_hint:
            prof = self.resolver.get_by_code(stock_code_hint)
            if prof:
                code, name = prof.stock_code, prof.latest_short_name
            else:
                matches = self.resolver.resolve(stock_code_hint, limit=1)
                if matches:
                    code, name = matches[0].stock_code, matches[0].latest_short_name

        front_text = doc.filename + "\n" + "\n".join(p.combined_markdown for p in doc.pages[:5])
        if not code:
            found = self.resolver.extract_companies_from_query(front_text[:6000])
            if found:
                code, name = found[0].stock_code, found[0].latest_short_name

        year = report_year_hint
        if year is None:
            ym = _YEAR_RE.search(front_text[:4000])
            if ym:
                year = int(ym.group(1))
            else:
                # 兜底匹配文件名里的 4 位年份（如 科大讯飞_2024.pdf）
                fn_ym = re.search(r"(20[12]\d)", doc.filename)
                if fn_ym:
                    year = int(fn_ym.group(1))

        return code, name, year

    def _fetch_official_metrics(self, stock_code: str, report_year: int) -> dict[str, float | None]:
        """从本地只读 DuckDB `financials_annual` 抽取目标公司目标年度的权威合并报表指标。"""
        conn = duckdb.connect(str(self.settings.paths.warehouse_path), read_only=True)
        conn.execute(f"SET memory_limit='{self.settings.duckdb.memory_limit}';")
        try:
            cols_info = conn.execute("DESCRIBE financials_annual").fetchall()
            avail_cols = {str(r[0]) for r in cols_info}

            wanted_cols = [
                c
                for _, cand_cols, _ in _ANCHOR_SPECS
                for c in cand_cols
                if c in avail_cols
            ]
            wanted_cols = list(dict.fromkeys(wanted_cols))
            if not wanted_cols:
                return {}

            select_expr = ", ".join(f'"{c}"' for c in wanted_cols)
            row = conn.execute(
                f"""
                SELECT {select_expr}
                FROM financials_annual
                WHERE stock_code = ? AND report_year = ? AND "报表类型编码" = 'A'
                LIMIT 1
                """,
                [stock_code, report_year],
            ).fetchone()
            if not row:
                return {}
            return {
                col: (float(val) if val is not None else None)
                for col, val in zip(wanted_cols, row)
            }
        finally:
            conn.close()

    def reconcile(
        self,
        doc: ParsedPDFDocument,
        *,
        stock_code_hint: str | None = None,
        report_year_hint: int | None = None,
    ) -> ReconciliationReport:
        """执行端到端财务锚点抽取与权威数仓交叉对账，输出可审计对账报告。"""
        code, name, year = self._detect_company_and_year(doc, stock_code_hint, report_year_hint)
        if not code or not year:
            return ReconciliationReport(
                verification_status="unverified_new_period",
                stock_code=code,
                company_name=name,
                report_year=year,
                matched_metrics=0,
                conflict_count=0,
                max_deviation_pct=None,
                summary="未能自动定位到明确的 A 股公司代码或报告年份，该文档已标记为【未核验用户上传来源】，仅限隔离检索参考。",
            )

        official = self._fetch_official_metrics(code, year)
        if not official:
            return ReconciliationReport(
                verification_status="unverified_new_period",
                stock_code=code,
                company_name=name,
                report_year=year,
                matched_metrics=0,
                conflict_count=0,
                max_deviation_pct=None,
                summary=(
                    f"权威财务数仓暂未收录 {name or code}（{code}）{year} 年度合并报表，"
                    "文档标记为【未核验新周期用户上传】，回答时将显式标注来源边界。"
                ),
            )

        # 扫描前 20 页（涵盖主要会计数据和财务指标 + 合并三表）抽取锚点数值
        scan_pages = doc.pages[:20]
        checks: list[MetricCheck] = []
        matched = 0
        conflicts = 0
        minor_diffs = 0
        deviations: list[float] = []

        for metric_name, official_candidates, label_patterns in _ANCHOR_SPECS:
            off_val: float | None = None
            for cand in official_candidates:
                if official.get(cand) is not None:
                    off_val = official[cand]
                    break

            pdf_val: float | None = None
            used_unit = "元"
            excerpt = ""
            for p in scan_pages:
                val_y, unit_u, ex = _extract_anchor_from_text(
                    p.combined_markdown,
                    label_patterns,
                    default_unit=p.unit_hint or "元",
                )
                if val_y is not None:
                    pdf_val, used_unit, excerpt = val_y, unit_u, ex
                    break

            if pdf_val is None:
                continue

            if off_val is None or abs(off_val) < 1e-6:
                checks.append(
                    MetricCheck(
                        metric_name=metric_name,
                        pdf_value_yuan=round(pdf_val, 2),
                        official_value_yuan=off_val,
                        deviation_pct=None,
                        sign_flipped=False,
                        status="missing_official",
                        raw_excerpt=excerpt,
                        unit_applied=used_unit,
                    )
                )
                continue

            matched += 1
            sign_flipped = (pdf_val > 0 and off_val < 0) or (pdf_val < 0 and off_val > 0)
            dev_pct = round(abs(pdf_val - off_val) / abs(off_val) * 100.0, 2)
            deviations.append(dev_pct)

            if sign_flipped or dev_pct > 5.0:
                status = "conflict"
                conflicts += 1
            elif dev_pct > 1.5:
                status = "minor_diff"
                minor_diffs += 1
            else:
                status = "verified"

            checks.append(
                MetricCheck(
                    metric_name=metric_name,
                    pdf_value_yuan=round(pdf_val, 2),
                    official_value_yuan=round(off_val, 2),
                    deviation_pct=dev_pct,
                    sign_flipped=sign_flipped,
                    status=status,
                    raw_excerpt=excerpt,
                    unit_applied=used_unit,
                )
            )

        max_dev = max(deviations) if deviations else None

        if matched == 0:
            verdict = "unverified_new_period"
            summary = (
                f"已识别为 {name or code}（{code}）{year} 年相关文档，但未在正文/表格中抽取出可与权威数仓直接比对的核心财务锚点，"
                "已标记为【未核验用户上传来源】。"
            )
        elif conflicts > 0:
            verdict = "conflict_suspected"
            bad_names = "、".join(c.metric_name for c in checks if c.status == "conflict")
            summary = (
                f"高危数值冲突告警！上传文档在 {name or code}（{code}）{year} 年【{bad_names}】等 {conflicts} 项核心指标上"
                f"与国泰安权威合并报表存在显著偏差（最大偏差 {max_dev:.2f}%），疑似数据被篡改或口径严重错配，已触发隔离保护！"
            )
        elif minor_diffs > 0:
            verdict = "minor_diff"
            summary = (
                f"完成 {name or code}（{code}）{year} 年 {matched} 项核心财务指标对账，存在轻微偏差（最大 {max_dev:.2f}%，"
                "可能源于会计准则追溯重述或口径差异），回答时将以权威数仓口径为准并提示差异。"
            )
        else:
            verdict = "verified_consistent"
            summary = (
                f"已通过权威财务数仓交叉核验：{name or code}（{code}）{year} 年共 {matched} 项核心指标"
                f"与国泰安合并报表高度一致（最大偏差仅 {max_dev:.2f}% ≤ 1.5%）。"
            )

        return ReconciliationReport(
            verification_status=verdict,
            stock_code=code,
            company_name=name,
            report_year=year,
            matched_metrics=matched,
            conflict_count=conflicts,
            max_deviation_pct=max_dev,
            summary=summary,
            checks=checks,
        )
