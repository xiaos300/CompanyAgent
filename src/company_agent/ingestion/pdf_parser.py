"""表格感知 + 货币单位表头继承 PDF 解析器（PyMuPDF + pdfplumber）（L3 核心级注释）。

核心设计动机（解决金融年报 RAG 两大经典失真）：
    1. **表格串列失真**：传统 `pypdf` 抽取多列财报表格时会丢弃列对齐关系，把 2024 年和 2023 年数字拍扁成一团；
       本模块利用 `pdfplumber` 提取结构化二维表格并转为保真 Markdown 表格，同时用 `PyMuPDF (fitz)` 高速提取正文与页眉；
    2. **货币单位丢失（10,000 倍致命错算）**：年报常在表格上方单独一行写“单位：万元”或“单位：人民币元”，
       传统定长切片切断表头后 LLM 极易把万元当元；本模块实现 **表头单位与章节上下文继承算法**，
       自动向上回溯捕捉货币单位与当前章节标题并注入每个切片头部。

硬件约束：
    在 7.3GB WSL 内存 + 8GB RTX 5060 Ti 显存下完全 CPU 轻量运行（峰值内存 <300MB、零显存争抢），
    并提供 `parse_pdf_plain_baseline()`（纯 `pypdf`）用于可控消融实验对比。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pdfplumber
import pymupdf
from pypdf import PdfReader

from company_agent.rag.cleaner import clean_annual_report_text

# 识别常见财报货币单位声明（如：单位：元 / 单位: 万元 / 币种：人民币 单位：亿元）
_UNIT_RE = re.compile(
    r"(?:单位|金额单位)\s*[:：]\s*(?:人民币\s*)?(亿元|万元|千元|百万元|元)"
)
# 识别年报标准章节标题（如：第一节 重要提示 / 第二节 公司简介和主要财务指标）
_SECTION_RE = re.compile(
    r"^\s*(第[一二三四五六七八九十\d]+[节章]\s*[^\n]{2,40}|[一二三四五六七八九十]+、\s*[^\n]{2,36})",
    re.MULTILINE,
)


@dataclass
class ParsedPage:
    page_number: int
    raw_text: str
    markdown_tables: list[str] = field(default_factory=list)
    unit_hint: str = ""
    section_hint: str = ""
    combined_markdown: str = ""


@dataclass
class ParsedChunk:
    chunk_index: int
    page_number: int
    section: str
    unit_hint: str
    has_table: bool
    text: str


@dataclass
class ParsedPDFDocument:
    filename: str
    page_count: int
    pages: list[ParsedPage]
    chunks: list[ParsedChunk]
    table_count: int
    detected_units: list[str]
    parser_mode: str = "table_aware"

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.combined_markdown for p in self.pages if p.combined_markdown)


def _format_table_to_markdown(rows: list[list[Any]]) -> str:
    """将 pdfplumber 抽取的二维单元格矩阵清洗并转为标准 GFM Markdown 表格。"""
    cleaned_rows: list[list[str]] = []
    for row in rows:
        if not row:
            continue
        cells = [re.sub(r"\s+", " ", str(c or "")).strip().replace("|", "\\|") for c in row]
        if any(cells):
            cleaned_rows.append(cells)

    if len(cleaned_rows) < 2:
        return ""

    col_count = max(len(r) for r in cleaned_rows)
    norm_rows = [r + [""] * (col_count - len(r)) for r in cleaned_rows]
    header = norm_rows[0]
    sep = ["---"] * col_count
    body = norm_rows[1:]

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for r in body:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def _chunk_page_markdown(
    *,
    page_number: int,
    section: str,
    unit_hint: str,
    markdown_text: str,
    has_table: bool,
    start_idx: int,
    max_chars: int = 1100,
    overlap_chars: int = 120,
) -> list[ParsedChunk]:
    """按段落与表格边界切分单页文本，并为每个切片注入章节与货币单位头部元数据。"""
    prefix_parts = [f"第{page_number}页"]
    if section:
        prefix_parts.append(f"章节:{section}")
    if unit_hint:
        prefix_parts.append(f"货币单位:{unit_hint}")
    header_tag = "[" + " | ".join(prefix_parts) + "]\n"

    body = markdown_text.strip()
    if not body:
        return []

    if len(body) <= max_chars:
        return [
            ParsedChunk(
                chunk_index=start_idx,
                page_number=page_number,
                section=section,
                unit_hint=unit_hint,
                has_table=has_table,
                text=header_tag + body,
            )
        ]

    # 按双换行分段聚合，尽量不把 Markdown 表格从中间硬截断
    blocks = [b.strip() for b in re.split(r"\n{2,}", body) if b.strip()]
    chunks: list[ParsedChunk] = []
    buf = ""
    idx = start_idx

    for blk in blocks:
        if buf and len(buf) + len(blk) + 2 > max_chars:
            chunks.append(
                ParsedChunk(
                    chunk_index=idx,
                    page_number=page_number,
                    section=section,
                    unit_hint=unit_hint,
                    has_table=("| --- |" in buf),
                    text=header_tag + buf.strip(),
                )
            )
            idx += 1
            tail = buf[-overlap_chars:] if overlap_chars > 0 and "| --- |" not in buf else ""
            buf = (tail + "\n\n" + blk).strip() if tail else blk
        else:
            buf = (buf + "\n\n" + blk).strip() if buf else blk

    if buf.strip():
        chunks.append(
            ParsedChunk(
                chunk_index=idx,
                page_number=page_number,
                section=section,
                unit_hint=unit_hint,
                has_table=("| --- |" in buf),
                text=header_tag + buf.strip(),
            )
        )
    return chunks


def parse_pdf_table_aware(
    pdf_path: Path | str,
    *,
    max_pages: int = 400,
    max_chars_per_chunk: int = 1100,
) -> ParsedPDFDocument:
    """使用 PyMuPDF + pdfplumber 执行表格感知与单位上下文继承解析。"""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF 文件不存在：{path}")

    doc = pymupdf.open(str(path))
    page_count = len(doc)
    if page_count == 0:
        doc.close()
        raise ValueError("上传的 PDF 文件为空（0 页）。")
    if page_count > max_pages:
        doc.close()
        raise ValueError(f"PDF 页数（{page_count} 页）超过安全上限（{max_pages} 页）。")

    pages: list[ParsedPage] = []
    chunks: list[ParsedChunk] = []
    table_count = 0
    detected_units: list[str] = []
    carry_section = ""
    carry_unit = ""

    try:
        with pdfplumber.open(str(path)) as plumber_pdf:
            for i in range(page_count):
                page_num = i + 1
                raw_fitz_text = doc[i].get_text("text") or ""
                cleaned_text = clean_annual_report_text(raw_fitz_text)

                # 章节与货币单位继承：若本页出现新章节/新单位则更新，否则继承上一页上下文
                sec_m = _SECTION_RE.search(cleaned_text)
                if sec_m:
                    carry_section = re.sub(r"\s+", " ", sec_m.group(1)).strip()

                unit_m = _UNIT_RE.search(cleaned_text)
                if unit_m:
                    carry_unit = unit_m.group(1)
                    if carry_unit not in detected_units:
                        detected_units.append(carry_unit)

                # 使用 pdfplumber 精准抽取页内表格并转 Markdown
                md_tables: list[str] = []
                try:
                    raw_tables = plumber_pdf.pages[i].extract_tables() or []
                    for tbl in raw_tables:
                        md_tbl = _format_table_to_markdown(tbl)
                        if md_tbl:
                            md_tables.append(md_tbl)
                            table_count += 1
                except Exception:
                    md_tables = []

                if md_tables:
                    # 将结构化 Markdown 表格紧跟正文说明之后输出，确保行列对齐不失真
                    combined = cleaned_text + "\n\n" + "\n\n".join(md_tables)
                else:
                    combined = cleaned_text

                page_obj = ParsedPage(
                    page_number=page_num,
                    raw_text=cleaned_text,
                    markdown_tables=md_tables,
                    unit_hint=carry_unit,
                    section_hint=carry_section,
                    combined_markdown=combined.strip(),
                )
                pages.append(page_obj)

                page_chunks = _chunk_page_markdown(
                    page_number=page_num,
                    section=carry_section,
                    unit_hint=carry_unit,
                    markdown_text=page_obj.combined_markdown,
                    has_table=bool(md_tables),
                    start_idx=len(chunks),
                    max_chars=max_chars_per_chunk,
                )
                chunks.extend(page_chunks)
    finally:
        doc.close()

    return ParsedPDFDocument(
        filename=path.name,
        page_count=page_count,
        pages=pages,
        chunks=chunks,
        table_count=table_count,
        detected_units=detected_units,
        parser_mode="table_aware",
    )


def parse_pdf_plain_baseline(
    pdf_path: Path | str,
    *,
    max_pages: int = 400,
    max_chars_per_chunk: int = 1100,
) -> ParsedPDFDocument:
    """传统纯文本 pypdf 基线解析器（无表格重构、无单位表头继承），用于 Phase 7 消融对比。"""
    path = Path(pdf_path)
    reader = PdfReader(str(path))
    page_count = min(len(reader.pages), max_pages)
    pages: list[ParsedPage] = []
    chunks: list[ParsedChunk] = []

    for i in range(page_count):
        page_num = i + 1
        txt = (reader.pages[i].extract_text() or "").strip()
        pages.append(
            ParsedPage(
                page_number=page_num,
                raw_text=txt,
                combined_markdown=txt,
            )
        )
        if txt:
            for start in range(0, len(txt), max_chars_per_chunk):
                seg = txt[start : start + max_chars_per_chunk].strip()
                if seg:
                    chunks.append(
                        ParsedChunk(
                            chunk_index=len(chunks),
                            page_number=page_num,
                            section="",
                            unit_hint="",
                            has_table=False,
                            text=seg,
                        )
                    )

    return ParsedPDFDocument(
        filename=path.name,
        page_count=page_count,
        pages=pages,
        chunks=chunks,
        table_count=0,
        detected_units=[],
        parser_mode="plain_pypdf",
    )
