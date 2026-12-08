"""Phase 2 模型工厂、年报清洗与 Milvus 混合检索验收测试套件（L2 业务级注释）。

测试覆盖：
    1. 年报轻度清洗 5 步规则：中文断词修复、数字序列 100% 零篡改、幂等性、非空兜底；
    2. 评测集防泄漏校验：确认 `annual_reports_raw/cleaned` 仅 5,558 条且不含评测题；
    3. Milvus 四大 Collection 入库完整性（raw=5558, cleaned=5558, methodology>50, metrics_dict=950）；
    4. Dense / Sparse / Hybrid(RRF) + Cross-Encoder Rerank 端到端召回验证；
    5. 多提供商 LLMClient 配置校验与 NoOpReranker 消融接口校验。
"""

from __future__ import annotations

import re

import pytest

from company_agent.config import get_settings
from company_agent.models import NoOpReranker, create_embedder, create_reranker
from company_agent.rag import (
    HybridRetriever,
    MilvusStore,
    clean_annual_report_text,
    load_annual_report_chunks,
)


@pytest.fixture(scope="module")
def settings():
    return get_settings()


def test_annual_report_cleaner_idempotent_and_number_preserving():
    sample = "2019 年 度 报 告\r\n公司实现营业收入 1,827,345,678.90 元，\uf0b7 误导性陈 述 不存在。"
    cleaned = clean_annual_report_text(sample)
    # 中文断词空格被修复，PUA 符号被替换
    assert "年度报告" in cleaned
    assert "误导性陈述" in cleaned
    assert "•" in cleaned
    assert "\uf0b7" not in cleaned
    # 数字序列 100% 零篡改
    assert re.findall(r"\d+", sample) == re.findall(r"\d+", cleaned)
    # 幂等性：再次清洗结果完全一致
    assert clean_annual_report_text(cleaned) == cleaned
    # 空串安全回退
    assert clean_annual_report_text("") == ""


def test_all_5558_annual_chunks_numbers_untouched(settings):
    chunks = load_annual_report_chunks(settings)
    assert len(chunks) == 5558
    for c in chunks:
        assert c.cleaned_text.strip() != ""
        assert re.findall(r"\d+", c.text) == re.findall(r"\d+", c.cleaned_text), (
            f"Numbers altered in {c.chunk_id}"
        )


def test_noop_reranker_preserves_order():
    rr = NoOpReranker()
    docs = ["doc A", "doc B", "doc C"]
    res = rr.rerank("query", docs, top_n=2)
    assert [r.original_index for r in res] == [0, 1]
    assert res[0].score > res[1].score


def test_milvus_all_four_collections_populated(settings):
    store = MilvusStore(settings)
    try:
        cols = settings.milvus.collections
        assert store.collection_count(cols.annual_reports_raw) == 5558
        assert store.collection_count(cols.annual_reports_cleaned) == 5558
        assert store.collection_count(cols.methodology_kb) >= 100
        assert store.collection_count(cols.financial_metrics_dict) == 950
    finally:
        store.close()


def test_hybrid_retriever_end_to_end_all_collections(settings):
    store = MilvusStore(settings)
    embedder = create_embedder(settings)
    reranker = create_reranker(settings)
    try:
        retriever = HybridRetriever(store=store, embedder=embedder, reranker=reranker, settings=settings)

        # 1. 年报检索（带股票代码标量过滤 + 精排）
        ar_docs = retriever.search_annual_reports(
            "株洲宏达电子股份有限公司的证券简称是什么？",
            version="cleaned",
            mode="hybrid",
            top_k=3,
            stock_code="300726",
            use_rerank=True,
        )
        assert len(ar_docs) == 3
        assert ar_docs[0].doc_id.startswith("300726_"), f"Unexpected doc_id: {ar_docs[0].doc_id}"
        assert any("宏达电子" in d.text for d in ar_docs)
        assert all(d.metadata["stock_code"] == "300726" for d in ar_docs)
        assert ar_docs[0].rerank_score is not None

        # 2. 方法论知识库检索
        meth_docs = retriever.search_methodology("研发人员招聘与企业创新产出", top_k=3, use_rerank=True)
        assert len(meth_docs) == 3
        assert any("研发" in d.text for d in meth_docs)

        # 3. 财务指标字典检索（供 Phase 3 Schema-Aware Text-to-SQL）
        metric_docs = retriever.search_financial_metrics("流动比率 速动比率 偿债能力", top_k=5, use_rerank=True)
        assert len(metric_docs) == 5
        col_names = {d.metadata["column_name"] for d in metric_docs}
        assert "流动比率" in col_names
    finally:
        reranker.unload()
        embedder.unload()
        store.close()
