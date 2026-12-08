"""年报轻度清洗与方法论知识库切分工具（L2 业务级注释）。

核心职责：
    1. 对 `annual_reports_20/chunks.jsonl` 的原始文本执行确定性、幂等的 5 步轻度清洗，生成 `cleaned_text`：
       - 修复 PDF 提取造成的中文汉字间孤立空格（如 `误导性陈 述` → `误导性陈述`），保留英文与数字边界空格；
       - 规整 Unicode 私有区（PUA）符号（`\uf0b7` → `•`、`\uf0e6` → `""`）；
       - 保留页眉与完整数字序列（100% 零篡改），确保 Raw 与 Cleaned 5,558 条 Chunk 严格一一对齐；
    2. 将方法论知识库（3 篇顶刊论文 JSONL + 5 份 Markdown 商业分析框架）切分为带重叠窗口的语义块，
       供 Milvus `methodology_kb` Collection 入库。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from company_agent.config import Settings

# 零宽断言匹配“两个汉字之间的孤立空格”，不破坏英文词间空格或数字列对齐
_CJK_SPACE_CJK_RE = re.compile(r"(?<=[\u4e00-\u9fff]) +(?=[\u4e00-\u9fff])")
# 匹配汉字与紧邻中文句内标点间的孤立空格（刻意不碰括号/书名号，保护表头分列）
_CJK_PUNCT_SPACE_RE = re.compile(
    r"(?<=[\u4e00-\u9fff]) +(?=[，。；：、？！])|(?<=[，。；：、？！]) +(?=[\u4e00-\u9fff])"
)
_MULTI_SPACE_RE = re.compile(r" {2,}")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_SPECIAL_HSPACE_RE = re.compile(r"[\t\u3000\xa0\u2002\u2003\u2009\ufeff]")


def clean_annual_report_text(raw_text: str) -> str:
    """对年报 Chunk 原文执行幂等 5 步轻度清洗，保留全部数字与关键结构。"""
    if not raw_text:
        return ""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    # Step 1: 统一特殊水平空白符为普通空格
    text = _SPECIAL_HSPACE_RE.sub(" ", text)
    # Step 2: 规整 PDF 提取残留的私有区项目符号
    text = text.replace("\uf0b7", "•").replace("\uf0e6", "")
    # Step 3: 消除中文词内断词空格（循环处理以覆盖连续单字空格如“年 度 报 告”）
    prev = None
    while prev != text:
        prev = text
        text = _CJK_SPACE_CJK_RE.sub("", text)
    # Step 4: 消除中文与句内标点间孤立空格
    text = _CJK_PUNCT_SPACE_RE.sub("", text)
    # Step 5: 规整行内多空格与 3+ 连续换行
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    text = _MULTI_NEWLINE_RE.sub("\n\n", "\n".join(lines)).strip()
    # 防空文本回退兜底，确保 Raw/Cleaned 严格 1:1 对齐
    return text if text else raw_text.strip()


@dataclass
class AnnualReportChunk:
    """标准化年报 Chunk 记录，同时保留原文 `text` 与轻度清洗后的 `cleaned_text`。"""

    chunk_id: str
    doc_id: str
    company: str
    company_short: str
    stock_code: str
    report_year: int
    page_number: int
    citation: str
    text_status: str
    text: str
    cleaned_text: str


def load_annual_report_chunks(
    settings: Settings,
    doc_ids: set[str] | None = None,
) -> list[AnnualReportChunk]:
    """只读加载 `dataset/annual_reports_20/chunks.jsonl`（严禁读取评测集文件）。"""
    chunks_path = settings.paths.annual_reports_dir / "chunks.jsonl"
    records: list[AnnualReportChunk] = []
    with open(chunks_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            raw = json.loads(line)
            if doc_ids and raw["doc_id"] not in doc_ids:
                continue
            raw_text = str(raw["text"])
            records.append(
                AnnualReportChunk(
                    chunk_id=str(raw["chunk_id"]),
                    doc_id=str(raw["doc_id"]),
                    company=str(raw["company"]),
                    company_short=str(raw["company_short"]),
                    stock_code=str(raw["stock_code"]).zfill(6),
                    report_year=int(raw["report_year"]),
                    page_number=int(raw["page_number"]),
                    citation=str(raw["citation"]),
                    text_status=str(raw.get("text_status", "normal")),
                    text=raw_text,
                    cleaned_text=clean_annual_report_text(raw_text),
                )
            )
    return records


def split_text_with_overlap(
    text: str,
    max_chars: int = 800,
    overlap_chars: int = 120,
) -> list[str]:
    """按段落/句号优先边界做滑动窗口切片，用于方法论论文与商业分析框架。"""
    cleaned = clean_annual_report_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    n = len(cleaned)
    while start < n:
        end = min(start + max_chars, n)
        if end < n:
            # 优先在窗口后半段寻找自然换行或句号作为断点，减少语义割裂
            cut = -1
            for sep in ("\n\n", "\n", "。", "；", "！", "？"):
                pos = cleaned.rfind(sep, start + max_chars // 2, end)
                if pos != -1:
                    cut = pos + len(sep)
                    break
            if cut > start:
                end = cut
        segment = cleaned[start:end].strip()
        if segment:
            chunks.append(segment)
        if end >= n:
            break
        start = max(end - overlap_chars, start + 1)
    return chunks


@dataclass
class MethodologyChunk:
    """方法论知识库切片记录（顶刊论文 + 商业分析框架）。"""

    chunk_id: str
    doc_id: str
    doc_type: str
    title: str
    page_number: int
    domain_tags: str
    applicable_tables: str
    citation: str
    text: str


def load_methodology_chunks(
    settings: Settings,
    max_chars: int = 800,
    overlap_chars: int = 120,
) -> list[MethodologyChunk]:
    """读取 `data/knowledge/methodology/manifest.jsonl` 并切分生成待入库块。"""
    meth_dir = settings.paths.methodology_dir
    manifest_path = meth_dir / "manifest.jsonl"
    chunks: list[MethodologyChunk] = []

    with open(manifest_path, encoding="utf-8") as f:
        docs = [json.loads(line) for line in f if line.strip()]

    for doc in docs:
        doc_id = doc["doc_id"]
        doc_type = doc["doc_type"]
        title = doc["title"]
        tags_str = ",".join(doc.get("domain_tags", []))
        tables_str = ",".join(doc.get("applicable_tables", []))

        if doc_type == "academic_paper":
            pages_path = meth_dir / doc["extracted_pages_path"]
            with open(pages_path, encoding="utf-8") as pf:
                for line in pf:
                    if not line.strip():
                        continue
                    page_rec = json.loads(line)
                    pno = int(page_rec["page_number"])
                    for idx, seg in enumerate(
                        split_text_with_overlap(page_rec["text"], max_chars=max_chars, overlap_chars=overlap_chars)
                    ):
                        # 在块首轻量注入标题上下文，显著提升跨页检索的语义辨识度
                        enriched = f"【{title}】\n{seg}"
                        chunks.append(
                            MethodologyChunk(
                                chunk_id=f"{doc_id}_p{pno:03d}_c{idx:02d}",
                                doc_id=doc_id,
                                doc_type=doc_type,
                                title=title,
                                page_number=pno,
                                domain_tags=tags_str,
                                applicable_tables=tables_str,
                                citation=f"方法论论文《{title}》P.{pno}",
                                text=enriched,
                            )
                        )
        else:
            md_path = meth_dir / doc["source_path"]
            content = md_path.read_text(encoding="utf-8")
            for idx, seg in enumerate(
                split_text_with_overlap(content, max_chars=max_chars, overlap_chars=overlap_chars)
            ):
                chunks.append(
                    MethodologyChunk(
                        chunk_id=f"{doc_id}_c{idx:02d}",
                        doc_id=doc_id,
                        doc_type=doc_type,
                        title=title,
                        page_number=1,
                        domain_tags=tags_str,
                        applicable_tables=tables_str,
                        citation=f"商业分析框架《{title}》",
                        text=seg,
                    )
                )
    return chunks


def load_financial_metrics_dict(settings: Settings) -> list[dict[str, Any]]:
    """读取 Phase 1 生成的 950 条国泰安财务指标字典，构造向量化文本。"""
    dict_path = settings.paths.processed_dir / "dictionary" / "financial_metrics_dict.jsonl"
    items: list[dict[str, Any]] = []
    with open(dict_path, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            rec = json.loads(line)
            col = rec["column_name"]
            cat = rec.get("category", "")
            code = rec.get("csmar_code", "")
            desc = rec.get("description", col)
            tables = []
            if rec.get("in_annual"):
                tables.append("financials_annual")
            if rec.get("in_quarterly"):
                tables.append("financials_quarterly")
            search_text = f"[{cat}] 指标列名：{col}（代码：{code}）。口径说明：{desc}"
            items.append(
                {
                    "metric_id": f"metric_{idx:04d}",
                    "column_name": col,
                    "csmar_code": code,
                    "category": cat,
                    "in_annual": bool(rec.get("in_annual", False)),
                    "in_quarterly": bool(rec.get("in_quarterly", False)),
                    "non_null_rate_annual": float(rec.get("non_null_rate_annual", 0.0)),
                    "tables": ",".join(tables),
                    "description": desc,
                    "text": search_text,
                }
            )
    return items
