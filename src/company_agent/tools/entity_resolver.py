"""企业实体消歧与归一化解析器（Entity Resolver）（L2 业务级注释）。

核心职责：
    1. 将用户自然语言中的任意公司表达（6 位股票代码、当前简称、公司全称、历史曾用名如“深发展A”→`000001`）
       精准映射到全局唯一主键 `stock_code` 与完整企业基础画像 `CompanyProfile`；
    2. 支持从复杂多企业对比问句（如“对比中科创达与同花顺的研发招聘趋势”）中自动抽取全部提及企业；
    3. 依托 Phase 1 构建的 DuckDB `company_aliases`（16,128 条）与 `company_master`（5,979 家），
       全部查询在内存哈希索引下亚毫秒级完成（启动加载耗时 < 50ms，零 LLM 调用成本）。

数据流向：
    用户文本 / 公司名称 → `EntityResolver.resolve()` / `extract_companies_from_query()` → `list[CompanyProfile]`。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

import duckdb

from company_agent.config import Settings, get_settings

# 匹配 6 位数字股票代码（排除紧邻前后数字的长串如年份或金额）
_STOCK_CODE_RE = re.compile(r"(?<!\d)(\d{6})(?!\d)")


@dataclass
class CompanyProfile:
    """统一企业基础画像（关联财务、地理与年报元数据）。"""

    stock_code: str
    latest_short_name: str
    full_name: str | None
    industry_code: str | None
    industry_name: str | None
    province: str | None
    city: str | None
    fin_year_min: int | None
    fin_year_max: int | None
    reg_office_distance_km: float | None
    is_reg_office_separated: bool | None
    has_annual_report_2019: bool
    annual_report_doc_id: str | None
    matched_alias: str | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "stock_code": self.stock_code,
            "short_name": self.latest_short_name,
            "full_name": self.full_name,
            "industry": self.industry_name,
            "region": f"{self.province or ''}-{self.city or ''}".strip("-"),
            "fin_years": f"{self.fin_year_min}-{self.fin_year_max}" if self.fin_year_min else None,
            "has_annual_report_2019": self.has_annual_report_2019,
            "matched_alias": self.matched_alias,
        }


def _normalize_key(text: str) -> str:
    """移除空白与常见括号差异并转大写，提高中英文简称匹配鲁棒性。"""
    s = re.sub(r"\s+", "", text or "")
    s = s.replace("（", "(").replace("）", ")")
    return s.upper()


class EntityResolver:
    """基于 `company_master` + `company_aliases` 的极速内存实体解析器。"""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._profiles: dict[str, CompanyProfile] = {}
        self._alias_to_codes: dict[str, list[str]] = {}
        # 仅保留长度 >= 2 的中文/有效别名用于自由文本子串扫描（按长度降序避免短词抢先匹配）
        self._scan_aliases: list[tuple[str, str]] = []
        self._load_index()

    def _load_index(self) -> None:
        conn = duckdb.connect(str(self.settings.paths.warehouse_path), read_only=True)
        conn.execute(f"SET memory_limit='{self.settings.duckdb.memory_limit}';")
        try:
            master_rows = conn.execute(
                """
                SELECT
                    stock_code, latest_short_name, full_name,
                    industry_code, industry_name, province, city,
                    fin_year_min, fin_year_max,
                    reg_office_distance_km, is_reg_office_separated,
                    has_annual_report_2019, annual_report_doc_id
                FROM company_master
                """
            ).fetchall()
            for r in master_rows:
                prof = CompanyProfile(
                    stock_code=r[0],
                    latest_short_name=r[1] or r[0],
                    full_name=r[2],
                    industry_code=r[3],
                    industry_name=r[4],
                    province=r[5],
                    city=r[6],
                    fin_year_min=int(r[7]) if r[7] is not None else None,
                    fin_year_max=int(r[8]) if r[8] is not None else None,
                    reg_office_distance_km=float(r[9]) if r[9] is not None else None,
                    is_reg_office_separated=bool(r[10]) if r[10] is not None else None,
                    has_annual_report_2019=bool(r[11]),
                    annual_report_doc_id=r[12],
                )
                self._profiles[prof.stock_code] = prof

            alias_rows = conn.execute(
                "SELECT alias, alias_normalized, stock_code FROM company_aliases"
            ).fetchall()
            for alias, alias_norm, code in alias_rows:
                norm = _normalize_key(alias_norm or alias)
                if not norm:
                    continue
                self._alias_to_codes.setdefault(norm, [])
                if code not in self._alias_to_codes[norm]:
                    self._alias_to_codes[norm].append(code)
                # 排除纯数字、退市/ST前缀冲突短词（长度 < 3 的高频通用词如“中国”会误触发）
                if not norm.isdigit() and len(norm) >= 3 and not norm.startswith(("*ST", "ST", "S*ST")):
                    self._scan_aliases.append((norm, alias))
        finally:
            conn.close()

        # 按别名长度降序排列，保证“安科瑞电气股份有限公司”优先于“安科瑞”被匹配
        self._scan_aliases.sort(key=lambda x: len(x[0]), reverse=True)

    def get_by_code(self, stock_code: str) -> CompanyProfile | None:
        code = str(stock_code).strip().zfill(6)
        return self._profiles.get(code)

    def resolve(self, name_or_code: str, limit: int = 5) -> list[CompanyProfile]:
        """将单个公司名称、简称、曾用名或股票代码解析为候选 `CompanyProfile` 列表。"""
        raw = (name_or_code or "").strip()
        if not raw:
            return []

        # 1. 精确 6 位代码匹配
        if raw.isdigit() and len(raw) <= 6:
            prof = self.get_by_code(raw)
            if prof:
                return [self._clone_with_alias(prof, prof.stock_code)]

        norm = _normalize_key(raw)
        # 2. 精确别名匹配（涵盖最新简称、全称与历史曾用名，如“深发展A”）
        if norm in self._alias_to_codes:
            codes = self._alias_to_codes[norm]
            return self._rank_profiles(codes, matched_alias=raw)[:limit]

        # 3. 去除常见企业后缀（如“股份有限公司”“有限公司”“集团”）再试精确匹配
        stripped = re.sub(r"(股份)?有限公司|有限责任公司|集团", "", norm)
        if stripped and stripped in self._alias_to_codes:
            return self._rank_profiles(self._alias_to_codes[stripped], matched_alias=raw)[:limit]

        # 4. 子串模糊匹配（优先命中核心 20 家年报企业及别名长度最接近者）
        candidates: dict[str, tuple[int, str]] = {}
        for alias_norm, codes in self._alias_to_codes.items():
            if len(alias_norm) < 2 or alias_norm.isdigit():
                continue
            if norm in alias_norm or (len(alias_norm) >= 3 and alias_norm in norm):
                diff = abs(len(alias_norm) - len(norm))
                for c in codes:
                    prev = candidates.get(c)
                    if prev is None or diff < prev[0]:
                        candidates[c] = (diff, alias_norm)

        sorted_codes = sorted(
            candidates.keys(),
            key=lambda c: (
                not self._profiles[c].has_annual_report_2019,
                candidates[c][0],
            ),
        )
        return [
            self._clone_with_alias(self._profiles[c], candidates[c][1])
            for c in sorted_codes[:limit]
            if c in self._profiles
        ]

    def extract_companies_from_query(self, query: str, max_companies: int = 5) -> list[CompanyProfile]:
        """从自由自然语言问句中抽取所有提及的上市公司（先扫 6 位代码，再按最长别名优先扫描）。"""
        found_codes: list[str] = []
        matched_map: dict[str, str] = {}

        # Step 1: 抽取 6 位有效股票代码
        for m in _STOCK_CODE_RE.finditer(query):
            code = m.group(1)
            if code in self._profiles and code not in found_codes:
                found_codes.append(code)
                matched_map[code] = code

        # Step 2: 最长别名优先扫描（使用消费掩码防止同一段文字重复匹配多个子串）
        q_norm = _normalize_key(query)
        consumed = [False] * len(q_norm)
        # 额外过滤极易与日常词汇冲突的 2~3 字通用词
        stop_aliases = {"有限公司", "股份公司", "新能源", "互联网", "电子信息", "人工智能", "大数据", "科技股"}

        for alias_norm, orig_alias in self._scan_aliases:
            if alias_norm in stop_aliases:
                continue
            idx = q_norm.find(alias_norm)
            if idx == -1:
                continue
            end = idx + len(alias_norm)
            if any(consumed[idx:end]):
                continue
            codes = self._alias_to_codes.get(alias_norm, [])
            if not codes:
                continue
            # 若存在同名冲突，优先选核心 20 家年报企业或最新简称完全一致的企业
            best = self._rank_profiles(codes, matched_alias=orig_alias)[0]
            if best.stock_code not in found_codes:
                found_codes.append(best.stock_code)
                matched_map[best.stock_code] = orig_alias
            for i in range(idx, end):
                consumed[i] = True
            if len(found_codes) >= max_companies:
                break

        return [
            self._clone_with_alias(self._profiles[c], matched_map[c])
            for c in found_codes[:max_companies]
        ]

    def _rank_profiles(self, codes: list[str], matched_alias: str) -> list[CompanyProfile]:
        profs = [self._profiles[c] for c in codes if c in self._profiles]
        profs.sort(
            key=lambda p: (
                not p.has_annual_report_2019,
                _normalize_key(p.latest_short_name) != _normalize_key(matched_alias),
                -(p.fin_year_max or 0),
            )
        )
        return [self._clone_with_alias(p, matched_alias) for p in profs]

    @staticmethod
    def _clone_with_alias(p: CompanyProfile, alias: str) -> CompanyProfile:
        return CompanyProfile(
            stock_code=p.stock_code,
            latest_short_name=p.latest_short_name,
            full_name=p.full_name,
            industry_code=p.industry_code,
            industry_name=p.industry_name,
            province=p.province,
            city=p.city,
            fin_year_min=p.fin_year_min,
            fin_year_max=p.fin_year_max,
            reg_office_distance_km=p.reg_office_distance_km,
            is_reg_office_separated=p.is_reg_office_separated,
            has_annual_report_2019=p.has_annual_report_2019,
            annual_report_doc_id=p.annual_report_doc_id,
            matched_alias=alias,
        )
