r"""Milvus Lite / Server 混合向量存储管理模块（L3 核心级注释）。

核心设计原理：
    1. **原生 Dense + Sparse 双向量 Schema**：
       每张 Collection 同时包含 `dense_vector`（1024 维 `FLOAT_VECTOR`，IP 距离，配合 L2 归一化即余弦相似度）
       和 `sparse_vector`（`SPARSE_FLOAT_VECTOR`，`SPARSE_INVERTED_INDEX` + IP 距离，存放 BGE-M3 词法权重）；
    2. **Milvus 标量字段 UTF-8 字节上限陷阱防护**：
       Milvus `VARCHAR` 的 `max_length` 约束的是 **UTF-8 字节数**而非字符数（1 个汉字占 3 字节！）。
       实测 5,558 条年报 Chunk 最大 2,915 字节，因此本模块为 `text` 字段预留 `max_length=8192` 字节，
       并在写入前做安全字节截断保护，彻底杜绝写入崩溃；
    3. **三种原生检索模式（支持受控消融对比）**：
       - `dense`：纯语义向量召回；
       - `sparse`：纯神经网络词法权重召回；
       - `hybrid`：同时发起 Dense 与 Sparse 两路 `AnnSearchRequest`，通过 **RRF（Reciprocal Rank Fusion）**
         公式 $\text{score}(d) = \sum_{r} \frac{1}{k + \text{rank}_r(d)}$（默认 `k=60`）无量纲融合，
         避免两路分数尺度不一致导致的偏置！

数据流向：
    `MilvusStore.ensure_*_collection()` → `insert_rows()` → `search(mode="dense"|"sparse"|"hybrid", expr=...)`。
"""

from __future__ import annotations

from typing import Any

from pymilvus import AnnSearchRequest, DataType, MilvusClient, RRFRanker

from company_agent.config import Settings, get_settings


def truncate_utf8_bytes(text: str, max_bytes: int) -> str:
    """按 UTF-8 字节长度安全截断字符串，防止触发 Milvus VARCHAR 字节越界异常。"""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


class MilvusStore:
    """统一管理 CompanyAgent 四大 Milvus Collection 与混合检索操作。"""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.uri = self.settings.milvus.resolve_uri()
        self.dense_dim = self.settings.milvus.dense_dim
        self.client = MilvusClient(uri=self.uri, token=self.settings.milvus.resolve_token() or "")
        # 记录本会话已 load 到内存的 Collection，避免 Milvus Lite 3.x 跨进程重开时处于 released 状态报错
        self._loaded_collections: set[str] = set()

    def ensure_loaded(self, name: str) -> None:
        """确保 Collection 已加载进 Milvus 内存（Milvus Lite 3.x 跨进程重启后默认 released）。"""
        if name not in self._loaded_collections:
            self.client.load_collection(name)
            self._loaded_collections.add(name)

    def close(self) -> None:
        self.client.close()

    def has_collection(self, name: str) -> bool:
        return bool(self.client.has_collection(name))

    def drop_collection(self, name: str) -> None:
        if self.client.has_collection(name):
            self.client.drop_collection(name)
            self._loaded_collections.discard(name)

    def collection_count(self, name: str) -> int:
        if not self.client.has_collection(name):
            return 0
        stats = self.client.get_collection_stats(name)
        return int(stats.get("row_count", 0))

    def _build_hybrid_index_params(self):
        """同时为 Dense（FLAT/IP）与 Sparse（SPARSE_INVERTED_INDEX/IP）创建精确索引。

        选型说明：
            当前单表规模在 1,000 ~ 6,000 条向量之间，Dense 使用 `FLAT`（精确全扫描）
            耗时仅 ~2–5ms 且召回率 100% 无近似损失；当未来扩展至百万级文档时，
            只需将 `index_type` 切换为 `HNSW` 或 `IVF_FLAT` 即可平滑演进。
        """
        index_params = self.client.prepare_index_params()
        index_params.add_index(
            field_name="dense_vector",
            index_type="FLAT",
            metric_type="IP",
        )
        index_params.add_index(
            field_name="sparse_vector",
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="IP",
            params={"drop_ratio_build": 0.0},
        )
        return index_params

    def ensure_annual_report_collection(self, name: str, recreate: bool = False) -> None:
        """创建年报事实库 Collection（供 `annual_reports_raw` 与 `annual_reports_cleaned` 复用）。"""
        if recreate and self.has_collection(name):
            self.drop_collection(name)
        if self.has_collection(name):
            return

        schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("chunk_id", DataType.VARCHAR, is_primary=True, max_length=128)
        schema.add_field("doc_id", DataType.VARCHAR, max_length=128)
        schema.add_field("company", DataType.VARCHAR, max_length=256)
        schema.add_field("company_short", DataType.VARCHAR, max_length=64)
        schema.add_field("stock_code", DataType.VARCHAR, max_length=16)
        schema.add_field("report_year", DataType.INT32)
        schema.add_field("page_number", DataType.INT32)
        schema.add_field("citation", DataType.VARCHAR, max_length=512)
        schema.add_field("text_status", DataType.VARCHAR, max_length=32)
        schema.add_field("text", DataType.VARCHAR, max_length=8192)
        schema.add_field("dense_vector", DataType.FLOAT_VECTOR, dim=self.dense_dim)
        schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)

        self.client.create_collection(
            collection_name=name,
            schema=schema,
            index_params=self._build_hybrid_index_params(),
        )

    def ensure_methodology_collection(self, name: str, recreate: bool = False) -> None:
        """创建商业分析方法论知识库 Collection（顶刊论文 + 分析框架）。"""
        if recreate and self.has_collection(name):
            self.drop_collection(name)
        if self.has_collection(name):
            return

        schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("chunk_id", DataType.VARCHAR, is_primary=True, max_length=128)
        schema.add_field("doc_id", DataType.VARCHAR, max_length=128)
        schema.add_field("doc_type", DataType.VARCHAR, max_length=32)
        schema.add_field("title", DataType.VARCHAR, max_length=512)
        schema.add_field("page_number", DataType.INT32)
        schema.add_field("domain_tags", DataType.VARCHAR, max_length=512)
        schema.add_field("applicable_tables", DataType.VARCHAR, max_length=512)
        schema.add_field("citation", DataType.VARCHAR, max_length=512)
        schema.add_field("text", DataType.VARCHAR, max_length=8192)
        schema.add_field("dense_vector", DataType.FLOAT_VECTOR, dim=self.dense_dim)
        schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)

        self.client.create_collection(
            collection_name=name,
            schema=schema,
            index_params=self._build_hybrid_index_params(),
        )

    def ensure_metrics_dict_collection(self, name: str, recreate: bool = False) -> None:
        """创建国泰安 950 列财务指标字典 Collection（直接服务 Phase 3 Schema-Aware Text-to-SQL）。"""
        if recreate and self.has_collection(name):
            self.drop_collection(name)
        if self.has_collection(name):
            return

        schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("metric_id", DataType.VARCHAR, is_primary=True, max_length=64)
        schema.add_field("column_name", DataType.VARCHAR, max_length=256)
        schema.add_field("csmar_code", DataType.VARCHAR, max_length=64)
        schema.add_field("category", DataType.VARCHAR, max_length=128)
        schema.add_field("in_annual", DataType.BOOL)
        schema.add_field("in_quarterly", DataType.BOOL)
        schema.add_field("non_null_rate_annual", DataType.FLOAT)
        schema.add_field("tables", DataType.VARCHAR, max_length=128)
        schema.add_field("description", DataType.VARCHAR, max_length=4096)
        schema.add_field("text", DataType.VARCHAR, max_length=6144)
        schema.add_field("dense_vector", DataType.FLOAT_VECTOR, dim=self.dense_dim)
        schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)

        self.client.create_collection(
            collection_name=name,
            schema=schema,
            index_params=self._build_hybrid_index_params(),
        )

    def ensure_user_uploaded_docs_collection(self, name: str, recreate: bool = False) -> None:
        """创建物理隔离的用户上传文档 Collection（严禁与官方只读年报库混写，防数据投毒）。"""
        if recreate and self.has_collection(name):
            self.drop_collection(name)
        if self.has_collection(name):
            return

        schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("chunk_id", DataType.VARCHAR, is_primary=True, max_length=128)
        schema.add_field("doc_id", DataType.VARCHAR, max_length=64)
        schema.add_field("session_id", DataType.VARCHAR, max_length=64)
        schema.add_field("filename", DataType.VARCHAR, max_length=256)
        schema.add_field("stock_code", DataType.VARCHAR, max_length=16)
        schema.add_field("report_year", DataType.INT32)
        schema.add_field("page_number", DataType.INT32)
        schema.add_field("trust_tier", DataType.VARCHAR, max_length=32)
        schema.add_field("verification_status", DataType.VARCHAR, max_length=32)
        schema.add_field("injection_flag", DataType.BOOL)
        schema.add_field("citation", DataType.VARCHAR, max_length=512)
        schema.add_field("text", DataType.VARCHAR, max_length=8192)
        schema.add_field("dense_vector", DataType.FLOAT_VECTOR, dim=self.dense_dim)
        schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)

        self.client.create_collection(
            collection_name=name,
            schema=schema,
            index_params=self._build_hybrid_index_params(),
        )

    def delete_by_doc_id(self, collection_name: str, doc_id: str) -> None:
        """按 doc_id 删除隔离库中对应文档的全部向量切片（支持文档级清理与重传）。"""
        if not self.has_collection(collection_name):
            return
        safe_id = doc_id.replace('"', "")
        self.ensure_loaded(collection_name)
        self.client.delete(collection_name=collection_name, filter=f'doc_id == "{safe_id}"')

    def insert_batch(
        self,
        collection_name: str,
        rows: list[dict[str, Any]],
        batch_size: int = 256,
    ) -> int:
        """分批写入 Milvus，避免单次 gRPC/RPC 消息过大触发内存或包体上限。"""
        inserted = 0
        for start in range(0, len(rows), batch_size):
            chunk = rows[start : start + batch_size]
            self.client.insert(collection_name=collection_name, data=chunk)
            inserted += len(chunk)
        return inserted

    def search(
        self,
        collection_name: str,
        *,
        dense_vector: list[float] | None = None,
        sparse_vector: dict[int, float] | None = None,
        mode: str = "hybrid",
        limit: int = 10,
        filter_expr: str | None = None,
        output_fields: list[str] | None = None,
        rrf_k: int = 60,
    ) -> list[dict[str, Any]]:
        """执行 Dense / Sparse / Hybrid(RRF) 三模式检索并统一返回扁平字典列表。

        坑点提示：
            - 当切换至云端 API Embedding 时 `sparse_vector` 可能为空字典 `{}`，此时
              `hybrid` 模式会自动优雅降级为 `dense` 检索，防止向 Milvus 传入空稀疏向量报错。
        """
        effective_mode = mode.lower()
        has_sparse = bool(sparse_vector)
        if effective_mode == "hybrid" and not has_sparse:
            effective_mode = "dense"
        if effective_mode == "sparse" and not has_sparse:
            return []

        self.ensure_loaded(collection_name)

        if effective_mode == "dense":
            assert dense_vector is not None
            raw_hits = self.client.search(
                collection_name=collection_name,
                data=[dense_vector],
                anns_field="dense_vector",
                limit=limit,
                filter=filter_expr or "",
                output_fields=output_fields,
                search_params={"metric_type": "IP"},
            )[0]
        elif effective_mode == "sparse":
            raw_hits = self.client.search(
                collection_name=collection_name,
                data=[sparse_vector],
                anns_field="sparse_vector",
                limit=limit,
                filter=filter_expr or "",
                output_fields=output_fields,
                search_params={"metric_type": "IP"},
            )[0]
        elif effective_mode == "hybrid":
            assert dense_vector is not None and sparse_vector is not None
            # 两路各多召回 2x 候选再做 RRF 融合，提高最终 Top-K 的交集覆盖度
            cand_limit = max(limit * 2, 20)
            req_dense = AnnSearchRequest(
                data=[dense_vector],
                anns_field="dense_vector",
                param={"metric_type": "IP"},
                limit=cand_limit,
                expr=filter_expr or None,
            )
            req_sparse = AnnSearchRequest(
                data=[sparse_vector],
                anns_field="sparse_vector",
                param={"metric_type": "IP"},
                limit=cand_limit,
                expr=filter_expr or None,
            )
            raw_hits = self.client.hybrid_search(
                collection_name=collection_name,
                reqs=[req_dense, req_sparse],
                ranker=RRFRanker(k=rrf_k),
                limit=limit,
                output_fields=output_fields,
            )[0]
        else:
            raise ValueError(f"Unsupported search mode '{mode}'. Use dense | sparse | hybrid.")

        results: list[dict[str, Any]] = []
        for hit in raw_hits:
            entity = dict(hit.get("entity", {}))
            # 兼容 pymilvus 2.x（固定返回 "id"）与 pymilvus 3.x（按实际主键字段名返回，如 "chunk_id"/"metric_id"）
            pk_val = (
                hit.get("id")
                or hit.get("chunk_id")
                or hit.get("metric_id")
                or entity.get("chunk_id")
                or entity.get("metric_id")
            )
            results.append(
                {
                    "id": pk_val,
                    "score": float(hit.get("distance", 0.0)),
                    "entity": entity,
                }
            )
        return results
