"""中文 CommonMark/GFM Markdown 渲染修复工具（L1 普通级注释）。

背景与根因：
    Streamlit 前端采用 `react-markdown`（遵循 CommonMark 规范）。
    在 CommonMark 规范中，若 `**` 左侧紧邻中文汉字、右侧紧邻中文/英文标点（如 `呈现**“北京+深圳”双核布局**`），
    该 `**` 既不被视为左边界（left-flanking），也不被视为合法开闭分隔符，导致前端直接把原始 `**` 字符打印出来！

修复策略：
    跳过代码块（```...``` 与行内 `...`），在成对 `**...**` 边界处检测“汉字紧邻 `**` + 标点”或“标点 + `**` 紧邻汉字”，
    在 `**` 外侧自动补齐单个标准空格，使其 100% 满足 CommonMark 左/右边界分隔符规范。
"""

from __future__ import annotations

import re

# 匹配 Markdown 围栏代码块与行内代码，修复时原样跳过避免破坏 SQL/Python 代码
_CODE_SPLIT_RE = re.compile(r"(```[\s\S]*?```|`[^`\n]+`)")

# 常见中英文标点集合（位于 ** 内侧时在 CommonMark 中会阻断与紧邻汉字的加粗解析）
_PUNCT_CLASS = r"“”‘’\"'（）()《》<>【】\[\]「」『』、，。；：！？,.;:!?—\-·"

# 匹配非贪婪成对加粗片段 `**内容**`
_BOLD_SPAN_RE = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*")

# 兜底清除 LLM 偶发泄漏的内部调试型 `[来源: ...]` 括号（如 `[来源: 证据包 recruitment_evidence 为空]` / `[来源: DuckDB ...]`）
_INTERNAL_CITATION_LEAK_RE = re.compile(
    r"\s*\[来源\s*[:：][^\]\n]*(?:证据包|evidence|DuckDB|stock_code|recruitment_company_year|financials_annual|Python\s*沙箱|为空)[^\]\n]*\]",
    re.IGNORECASE,
)


def _is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


def _is_punct(ch: str) -> bool:
    return bool(re.match(f"[{_PUNCT_CLASS}]", ch))


def _fix_plain_segment(segment: str) -> str:
    """对非代码段中的成对 `**...**` 补齐 CommonMark 所需边界空格。"""
    out: list[str] = []
    last_end = 0
    n = len(segment)

    for m in _BOLD_SPAN_RE.finditer(segment):
        start, end = m.start(), m.end()
        inner = m.group(1)

        out.append(segment[last_end:start])

        # 检查开标签 `**`：若左侧紧邻汉字且内侧首字符为标点，在 `**` 前加空格
        need_space_before = (
            start > 0
            and _is_cjk(segment[start - 1])
            and bool(inner)
            and _is_punct(inner[0])
        )
        # 检查闭标签 `**`：若内侧尾字符为标点且右侧紧邻汉字，在 `**` 后加空格
        need_space_after = (
            end < n
            and _is_cjk(segment[end])
            and bool(inner)
            and _is_punct(inner[-1])
        )

        if need_space_before:
            out.append(" ")
        out.append(f"**{inner}**")
        if need_space_after:
            out.append(" ")

        last_end = end

    out.append(segment[last_end:])
    return "".join(out)


def normalize_cjk_markdown(text: str) -> str:
    """修复中文 Markdown 加粗边界语法并清除内部调试型来源泄漏，保证前端干净渲染。"""
    if not text:
        return ""
    parts = _CODE_SPLIT_RE.split(text)
    fixed: list[str] = []
    for idx, part in enumerate(parts):
        # 奇数索引为代码块/行内代码，原样保留
        if idx % 2 == 1:
            fixed.append(part)
        else:
            cleaned = _INTERNAL_CITATION_LEAK_RE.sub("", part)
            fixed.append(_fix_plain_segment(cleaned) if "**" in cleaned else cleaned)
    return "".join(fixed)


# ------------------------------------------------------------------
# 研报级来源溯源美化（将内部 DuckDB 表名/沙箱明细转为业务可读参考来源）
# ------------------------------------------------------------------
_STOCK_CODE_RE = re.compile(r"stock_code=['\"]?(\d{6})['\"]?")
_YEAR_RANGE_RE = re.compile(r"(\d{4}\s*-\s*\d{4})")
_SQL_ROWS_RE = re.compile(r"(\d+)\s*rows?")


def format_human_citation(
    raw: str,
    code_to_name: dict[str, str] | None = None,
    *,
    collapse_sandbox: bool = False,
) -> str:
    """将底层技术溯源字符串转换为面向商业决策者的研报级中文来源描述。"""
    text = (raw or "").strip()
    if not text:
        return ""

    lookup = code_to_name or {}
    code_match = _STOCK_CODE_RE.search(text)
    year_match = _YEAR_RANGE_RE.search(text)

    def _entity_tag() -> str:
        if not code_match:
            return ""
        code = code_match.group(1)
        name = lookup.get(code)
        return f"{name} {code}" if name else code

    if text.startswith("Python AST安全计算沙箱"):
        if collapse_sandbox:
            return "财务指标确定性计算校验（安全沙箱）"
        inner = text[len("Python AST安全计算沙箱") :].strip("()（） ")
        return f"财务指标安全沙箱校验（{inner}）" if inner else "财务指标安全沙箱校验"

    if "recruitment_company_year" in text or "recruitment_postings" in text:
        parts = [p for p in (_entity_tag(), year_match.group(1).replace(" ", "") if year_match else "") if p]
        suffix = f"（{'，'.join(parts)}）" if parts else ""
        return f"A 股上市公司招聘大数据{suffix}"

    if "company_addresses" in text:
        ent = _entity_tag()
        suffix = f"（{ent}）" if ent else ""
        return f"上市公司空间地理与区域生态数据库{suffix}"

    if "financials_annual" in text or "financials_quarterly" in text:
        parts = [p for p in (_entity_tag(), year_match.group(1).replace(" ", "") if year_match else "") if p]
        suffix = f"（{'，'.join(parts)}）" if parts else ""
        return f"A 股上市公司合并财务面板{suffix}"

    if text.startswith("DuckDB SQL"):
        rm = _SQL_ROWS_RE.search(text)
        rows_hint = f"（查询 {rm.group(1)} 条记录）" if rm else ""
        return f"国泰安 A 股多维财务与企业数仓{rows_hint}"

    return text


def build_numbered_sources(
    citations: list[str],
    resolved_companies: list[dict] | None = None,
) -> list[dict[str, str]]:
    """去重并生成研报级编号参考来源列表 `[{'ref': '[1]', 'label': '...'}, ...]`。"""
    code_to_name: dict[str, str] = {}
    for c in resolved_companies or []:
        code = str(c.get("stock_code", "")).strip()
        name = str(c.get("short_name", "")).strip()
        if code and name:
            code_to_name[code] = name

    seen: set[str] = set()
    numbered: list[dict[str, str]] = []
    for raw in citations:
        label = format_human_citation(raw, code_to_name, collapse_sandbox=True)
        if not label or label in seen:
            continue
        seen.add(label)
        numbered.append({"ref": f"[{len(numbered) + 1}]", "label": label})
    return numbered
