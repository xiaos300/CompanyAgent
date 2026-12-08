"""Organize & index the Enterprise Analysis Methodology Knowledge Base (papers + frameworks)."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

from pypdf import PdfReader
from rich.console import Console

from company_agent.config import Settings

console = Console()


PAPER_METADATA: dict[str, dict[str, Any]] = {
    "人才政策、研发人员招聘与企业创新_孙鲲鹏.pdf": {
        "doc_id": "paper_talent_policy_rd_innovation",
        "title": "人才政策、研发人员招聘与企业创新",
        "authors": "孙鲲鹏、罗婷、肖星",
        "source_journal": "经管实证顶刊论文（中央财经大学、清华大学经管学院）",
        "domain_tags": ["人才政策", "研发招聘", "企业创新", "区域异质性", "公司治理"],
        "applicable_tables": ["recruitment_postings", "recruitment_company_year", "financials_annual", "company_addresses"],
    },
    "社会保险降费与企业劳动力需...上市公司网络招聘的经验证据_景鹏.pdf": {
        "doc_id": "paper_social_insurance_labor_upgrading",
        "title": "社会保险降费与企业劳动力需求结构升级——来自上市公司网络招聘的经验证据",
        "authors": "景鹏、任成一、寇纲",
        "source_journal": "中国管理科学 (2024)",
        "domain_tags": ["社保降费", "劳动力需求结构", "高学历占比", "人力资本升级", "用工成本"],
        "applicable_tables": ["recruitment_postings", "recruitment_company_year", "financials_annual"],
    },
    "重点产业政策与人才需求——来自企业招聘面试的微观证据_刘毓芸.pdf": {
        "doc_id": "paper_industrial_policy_talent_demand",
        "title": "重点产业政策与人才需求——来自企业招聘面试的微观证据",
        "authors": "刘毓芸",
        "source_journal": "管理世界 (2020年第6期)",
        "domain_tags": ["产业政策", "人才需求", "薪酬溢价", "重点行业对比", "劳动力配置"],
        "applicable_tables": ["recruitment_postings", "recruitment_industry_year", "company_master"],
    },
}

FRAMEWORK_METADATA: dict[str, dict[str, Any]] = {
    "01_financial_health_and_dupont_framework.md": {
        "doc_id": "fw_financial_health_dupont",
        "title": "企业财务健康度与杜邦盈利拆解分析框架",
        "domain_tags": ["财务诊断", "杜邦分析", "偿债能力", "现金流质量", "同行对标"],
        "applicable_tables": ["financials_annual", "financials_quarterly", "financial_metrics_dict"],
    },
    "02_talent_strategy_and_innovation_framework.md": {
        "doc_id": "fw_talent_strategy_innovation",
        "title": "企业人才战略、组织扩张与创新转化分析框架",
        "domain_tags": ["人才战略", "组织扩张", "研发密度", "数智化转型", "薪酬竞争力"],
        "applicable_tables": ["recruitment_postings", "recruitment_company_year", "recruitment_industry_year"],
    },
    "03_spatial_layout_and_regional_ecosystem.md": {
        "doc_id": "fw_spatial_layout_regional",
        "title": "企业空间布局、总部-办公分离与区域生态分析框架",
        "domain_tags": ["空间布局", "总部办公分离", "区域产业集群", "跨城扩张", "地理分析"],
        "applicable_tables": ["company_addresses", "company_master", "recruitment_postings"],
    },
    "04_supply_chain_customer_and_mda_analysis.md": {
        "doc_id": "fw_supply_chain_mda",
        "title": "上市公司年报定性分析与商业模式拆解框架（MD&A 与供应链）",
        "domain_tags": ["年报分析", "MD&A", "客户集中度", "供应商风险", "商业模式"],
        "applicable_tables": ["annual_reports_20"],
    },
    "05_enterprise_decision_report_standard.md": {
        "doc_id": "fw_decision_report_standard",
        "title": "企业智能分析与商业决策辅助报告输出规范",
        "domain_tags": ["决策报告规范", "三角验证", "证据溯源", "防幻觉"],
        "applicable_tables": ["all"],
    },
}


def _clean_extracted_pdf_text(text: str) -> str:
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def build_methodology_kb(settings: Settings) -> dict[str, Any]:
    """Copy reference papers, extract clean page texts, and generate unified methodology manifest."""
    meth_dir = settings.paths.methodology_dir
    papers_dst = meth_dir / "papers"
    extracted_dir = meth_dir / "extracted_papers"
    frameworks_dir = meth_dir / "frameworks"
    papers_dst.mkdir(parents=True, exist_ok=True)
    extracted_dir.mkdir(parents=True, exist_ok=True)

    ref_src_dir = settings.paths.recruitment_dir / "参考文献"
    manifest_records: list[dict[str, Any]] = []

    # 1. Process academic PDF papers
    for pdf_path in sorted(ref_src_dir.glob("*.pdf")):
        dst_pdf = papers_dst / pdf_path.name
        if not dst_pdf.exists():
            shutil.copy2(pdf_path, dst_pdf)

        meta = PAPER_METADATA.get(
            pdf_path.name,
            {
                "doc_id": f"paper_{pdf_path.stem[:32]}",
                "title": pdf_path.stem,
                "authors": "未知",
                "source_journal": "参考文献",
                "domain_tags": ["企业研究"],
                "applicable_tables": [],
            },
        )
        reader = PdfReader(str(dst_pdf))
        pages_out = []
        total_chars = 0
        for idx, page in enumerate(reader.pages, start=1):
            raw_txt = _clean_extracted_pdf_text(page.extract_text() or "")
            total_chars += len(raw_txt)
            pages_out.append({"page_number": idx, "text": raw_txt})

        pages_jsonl = extracted_dir / f"{meta['doc_id']}_pages.jsonl"
        with open(pages_jsonl, "w", encoding="utf-8") as f:
            for p in pages_out:
                f.write(
                    json.dumps(
                        {
                            "doc_id": meta["doc_id"],
                            "title": meta["title"],
                            "doc_type": "academic_paper",
                            "page_number": p["page_number"],
                            "text": p["text"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        manifest_records.append(
            {
                **meta,
                "doc_type": "academic_paper",
                "source_path": str(dst_pdf.relative_to(meth_dir)),
                "extracted_pages_path": str(pages_jsonl.relative_to(meth_dir)),
                "page_count": len(reader.pages),
                "total_chars": total_chars,
            }
        )
        console.print(
            f"  [green]✓ Indexed paper:[/green] {meta['title']} ({len(reader.pages)} pages, {total_chars:,} chars)"
        )

    # 2. Index curated business & decision analysis Markdown frameworks
    for md_path in sorted(frameworks_dir.glob("*.md")):
        meta = FRAMEWORK_METADATA.get(
            md_path.name,
            {
                "doc_id": f"fw_{md_path.stem}",
                "title": md_path.stem,
                "domain_tags": ["分析框架"],
                "applicable_tables": [],
            },
        )
        content = md_path.read_text(encoding="utf-8")
        manifest_records.append(
            {
                **meta,
                "doc_type": "analysis_framework",
                "source_path": str(md_path.relative_to(meth_dir)),
                "page_count": 1,
                "total_chars": len(content),
            }
        )
        console.print(f"  [green]✓ Indexed framework:[/green] {meta['title']} ({len(content):,} chars)")

    manifest_path = meth_dir / "manifest.jsonl"
    with open(manifest_path, "w", encoding="utf-8") as f:
        for rec in manifest_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    console.print(
        f"[bold green]✓ Methodology KB manifest ready:[/bold green] {len(manifest_records)} documents -> {manifest_path}"
    )
    return {"manifest_path": str(manifest_path), "doc_count": len(manifest_records), "docs": manifest_records}
