"""统一混合检索与 Cross-Encoder 精排管线（L3 核心级注释）。

核心流程（Two-Stage Retrieval & Reranking）：
    1. **Query 编码**：通过 `BaseEmbedder` 将用户问题编码为 Dense(1024维) + Sparse(词法权重)；
    2. **一阶段粗召回（Recall）**：调用 Milvus 执行 `dense` / `sparse` / `hybrid (RRF)` 检索，
       支持按股票代码、公司简称、文档类型等标量过滤条件精准圈定范围，召回 `recall_k`（如 20）条候选；
    3. **二阶段精排（Rerank，可选）**：将 Top-`recall_k` 候选文本交给 `BaseReranker`
       （本地 `bge-reranker-v2-m3` Cross-Encoder）进行深层交互打分，截断输出 Top-`top_k`；
    4. **标准化输出**：返回带 `recall_score`、`rerank_score`、`citation` 与完整元数据的 `RetrievedDoc` 列表。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
from typing import Any

from company_agent.config import Settings, get_settings
from company_agent.models.embedder import BaseEmbedder
from company_agent.models.reranker import BaseReranker
from company_agent.rag.milvus_store import MilvusStore


@dataclass
class RetrievedDoc:
    """统一检索结果对象，供生成模块、Agent 反思模块与离线评测共用。"""

    doc_id: str
    score: float
    text: str
    citation: str
    recall_score: float
    rerank_score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class HybridRetriever:
    """封装年报事实库、方法论知识库与财务指标字典的统一检索器。"""

    def __init__(
        self,
        store: MilvusStore,
        embedder: BaseEmbedder,
        reranker: BaseReranker | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.settings = settings or get_settings()
        # 单卡 GPU 推理互斥锁：并发多工具执行时保护 BGE-M3 / Reranker 显存峰值与 CUDA 流安全，
        # 同时让 Milvus 检索、DuckDB SQL 与 DeepSeek HTTP I/O 保持真正并行。
        self._gpu_lock = threading.Lock()

    def _retrieve(
        self,
        collection_name: str,
        query: str,
        *,
        mode: str = "hybrid",
        top_k: int = 5,
        recall_k: int = 20,
        use_rerank: bool = True,
        filter_expr: str | None = None,
        output_fields: list[str] | None = None,
        citation_field: str = "citation",
    ) -> list[RetrievedDoc]:
        need_sparse = mode in ("sparse", "hybrid")
        with self._gpu_lock:
            emb = self.embedder.encode([query], return_sparse=need_sparse)
        dense_vec = emb.dense[0]
        sparse_vec = emb.sparse[0] if emb.sparse else {}

        # 若启用精排，一阶段多召回 recall_k 条候选；不启用精排则直接召回 top_k 条
        stage1_limit = max(recall_k, top_k) if (use_rerank and self.reranker is not None) else top_k
        hits = self.store.search(
            collection_name=collection_name,
            dense_vector=dense_vec,
            sparse_vector=sparse_vec,
            mode=mode,
            limit=stage1_limit,
            filter_expr=filter_expr,
            output_fields=output_fields,
        )
        if not hits:
            return []

        if use_rerank and self.reranker is not None:
            texts = [str(h["entity"].get("text", "")) for h in hits]
            with self._gpu_lock:
                reranked = self.reranker.rerank(query, texts, top_n=top_k)
            docs: list[RetrievedDoc] = []
            for item in reranked:
                orig = hits[item.original_index]
                ent = orig["entity"]
                docs.append(
                    RetrievedDoc(
                        doc_id=str(orig["id"]),
                        score=item.score,
                        recall_score=orig["score"],
                        rerank_score=item.score,
                        text=str(ent.get("text", "")),
                        citation=str(ent.get(citation_field, orig["id"])),
                        metadata={k: v for k, v in ent.items() if k != "text"},
                    )
                )
            return docs

        docs = []
        for h in hits[:top_k]:
            ent = h["entity"]
            docs.append(
                RetrievedDoc(
                    doc_id=str(h["id"]),
                    score=h["score"],
                    recall_score=h["score"],
                    rerank_score=None,
                    text=str(ent.get("text", "")),
                    citation=str(ent.get(citation_field, h["id"])),
                    metadata={k: v for k, v in ent.items() if k != "text"},
                )
            )
        return docs

    def search_annual_reports(
        self,
        query: str,
        *,
        version: str = "cleaned",
        mode: str = "hybrid",
        top_k: int = 5,
        recall_k: int = 20,
        use_rerank: bool = True,
        stock_code: str | None = None,
        company_short: str | None = None,
    ) -> list[RetrievedDoc]:
        """检索 20 家上市公司年报（支持 raw/cleaned 版本切换与股票代码/简称精确过滤）。"""
        cols = self.settings.milvus.collections
        collection = cols.annual_reports_cleaned if version == "cleaned" else cols.annual_reports_raw

        filters: list[str] = []
        if stock_code:
            filters.append(f'stock_code == "{stock_code.zfill(6)}"')
        if company_short:
            filters.append(f'company_short == "{company_short}"')
        expr = " and ".join(filters) if filters else None

        return self._retrieve(
            collection,
            query,
            mode=mode,
            top_k=top_k,
            recall_k=recall_k,
            use_rerank=use_rerank,
            filter_expr=expr,
            output_fields=[
                "chunk_id",
                "doc_id",
                "company",
                "company_short",
                "stock_code",
                "report_year",
                "page_number",
                "citation",
                "text_status",
                "text",
            ],
        )

    def search_methodology(
        self,
        query: str,
        *,
        mode: str = "hybrid",
        top_k: int = 5,
        recall_k: int = 15,
        use_rerank: bool = True,
        doc_type: str | None = None,
    ) -> list[RetrievedDoc]:
        """检索商业分析方法论知识库（学术顶刊实证论文 + 商业决策框架）。"""
        expr = f'doc_type == "{doc_type}"' if doc_type else None
        return self._retrieve(
            self.settings.milvus.collections.methodology_kb,
            query,
            mode=mode,
            top_k=top_k,
            recall_k=recall_k,
            use_rerank=use_rerank,
            filter_expr=expr,
            output_fields=[
                "chunk_id",
                "doc_id",
                "doc_type",
                "title",
                "page_number",
                "domain_tags",
                "applicable_tables",
                "citation",
                "text",
            ],
        )

    def search_financial_metrics(
        self,
        query: str,
        *,
        mode: str = "hybrid",
        top_k: int = 10,
        recall_k: int = 25,
        use_rerank: bool = True,
        table: str | None = None,
    ) -> list[RetrievedDoc]:
        """检索 950 列国泰安财务指标字典，供 Schema-Aware Text-to-SQL 动态选列。"""
        expr = None
        if table == "financials_annual":
            expr = "in_annual == true"
        elif table == "financials_quarterly":
            expr = "in_quarterly == true"

        return self._retrieve(
            self.settings.milvus.collections.financial_metrics_dict,
            query,
            mode=mode,
            top_k=top_k,
            recall_k=recall_k,
            use_rerank=use_rerank,
            filter_expr=expr,
            output_fields=[
                "metric_id",
                "column_name",
                "csmar_code",
                "category",
                "in_annual",
                "in_quarterly",
                "non_null_rate_annual",
                "tables",
                "description",
                "text",
            ],
            citation_field="column_name",
        )

    def search_user_docs(
        self,
        query: str,
        *,
        doc_ids: list[str] | None = None,
        stock_code: str | None = None,
        mode: str = "hybrid",
        top_k: int = 4,
        recall_k: int = 16,
        use_rerank: bool = True,
    ) -> list[RetrievedDoc]:
        """检索物理隔离的用户上传文档库（强制按 doc_ids 或 stock_code 过滤，绝不混入官方库）。"""
        col = self.settings.milvus.collections.user_uploaded_docs
        if not self.store.has_collection(col):
            return []
        if not doc_ids and not stock_code:
            return []

        filters: list[str] = []
        if doc_ids:
            safe_ids = [f'"{d.replace(chr(34), "")}"' for d in doc_ids if d]
            if safe_ids:
                filters.append(f"doc_id in [{', '.join(safe_ids)}]")
        if stock_code:
            filters.append(f'stock_code == "{stock_code.zfill(6)}"')
        filter_expr = " and ".join(filters) if filters else None

        return self._retrieve(
            col,
            query,
            mode=mode,
            top_k=top_k,
            recall_k=recall_k,
            use_rerank=use_rerank,
            filter_expr=filter_expr,
            output_fields=[
                "doc_id",
                "filename",
                "stock_code",
                "report_year",
                "page_number",
                "trust_tier",
                "verification_status",
                "injection_flag",
                "citation",
                "text",
            ],
        )
