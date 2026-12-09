"""可信动态文档入库编排流水线（TrustedDocumentPipeline）（L3 核心级注释）。

端到端处理链路（防 OOM + 防投毒 + 防提示词注入）：
    1. **安全与幂等前置检查**：
       - 文件大小上限（默认 `<= 30 MB`）与 `.pdf` 魔数校验（`%PDF-`）；
       - 计算 `SHA-256` 哈希实现秒级幂等去重（重复上传直接复用已有记录与对账报告）。
    2. **表格感知 + 单位继承解析**（`parse_pdf_table_aware`）：
       - 保留多列财报 Markdown 表格对齐与货币单位（元/万元/亿元）上下文。
    3. **间接提示词注入扫描清洗**（`scan_and_sanitize_injection`）：
       - 逐切片扫描并原地脱敏恶意指令覆盖/角色劫持片段，标记 `injection_flag`。
    4. **跨源财务锚点自动对账门禁**（`FinancialReconciler`）：
       - 毫秒级比对本地 DuckDB 949 列权威财务面板，产出四级可信裁决
         （`verified_consistent` / `minor_diff` / `conflict_suspected` / `unverified_new_period`）。
    5. **物理隔离向量入库**：
       - 小批次（`batch_size=16`）在单卡 `_gpu_lock` 保护下编码 BGE-M3 Dense+Sparse 向量，
       - **仅写入独立隔离的 `user_uploaded_docs` Collection**（绝不触碰官方只读 `annual_reports_cleaned`），
         元数据同步落盘 `StateStore.uploaded_documents`，支持文档级一键彻底删除。
"""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path
from typing import Any

from company_agent.config import PROJECT_ROOT, Settings, get_settings
from company_agent.ingestion.pdf_parser import parse_pdf_table_aware
from company_agent.ingestion.reconciler import FinancialReconciler
from company_agent.ingestion.security_guard import scan_and_sanitize_injection
from company_agent.rag.milvus_store import truncate_utf8_bytes
from company_agent.rag.retriever import HybridRetriever
from company_agent.storage.sqlite_store import StateStore
from company_agent.tools.entity_resolver import EntityResolver

MAX_UPLOAD_BYTES = 30 * 1024 * 1024  # 30 MB 硬上限，防 7.3GB WSL 内存 OOM


class TrustedDocumentPipeline:
    """面向用户上传 PDF 的安全解析、财务对账、隔离向量化与生命周期管理器。"""

    def __init__(
        self,
        *,
        retriever: HybridRetriever,
        state_store: StateStore,
        resolver: EntityResolver | None = None,
        settings: Settings | None = None,
        upload_dir: Path | str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.retriever = retriever
        self.state_store = state_store
        self.resolver = resolver or EntityResolver(self.settings)
        self.reconciler = FinancialReconciler(resolver=self.resolver, settings=self.settings)
        self.upload_dir = Path(upload_dir) if upload_dir else (PROJECT_ROOT / "data" / "uploads")
        self.upload_dir.mkdir(parents=True, exist_ok=True)

    def ingest_pdf_bytes(
        self,
        *,
        filename: str,
        content: bytes,
        stock_code_hint: str | None = None,
        report_year_hint: int | None = None,
        session_id: str = "default",
        batch_size: int = 16,
    ) -> dict[str, Any]:
        """接收 PDF 字节流并执行完整安全解析、财务对账与隔离向量入库。"""
        if not content:
            raise ValueError("上传文件内容为空。")
        if len(content) > MAX_UPLOAD_BYTES:
            raise ValueError(f"文件体积超过上限（最大允许 {MAX_UPLOAD_BYTES // (1024 * 1024)} MB）。")
        if not content[:8].lstrip().startswith(b"%PDF-"):
            raise ValueError("文件头校验失败：仅支持合法的 PDF 文档。")

        sha256 = hashlib.sha256(content).hexdigest()
        existing = self.state_store.find_document_by_sha256(sha256)
        if existing and existing.get("status") == "ready":
            return {**existing, "deduplicated": True}

        doc_id = f"udoc_{uuid.uuid4().hex[:10]}"
        safe_name = Path(filename or "uploaded.pdf").name
        saved_path = self.upload_dir / f"{doc_id}_{safe_name}"
        saved_path.write_bytes(content)

        return self._process_saved_pdf(
            doc_id=doc_id,
            doc_sha256=sha256,
            filename=safe_name,
            file_path=saved_path,
            file_size_bytes=len(content),
            stock_code_hint=stock_code_hint,
            report_year_hint=report_year_hint,
            session_id=session_id,
            batch_size=batch_size,
        )

    def ingest_pdf_file(
        self,
        pdf_path: Path | str,
        *,
        stock_code_hint: str | None = None,
        report_year_hint: int | None = None,
        session_id: str = "default",
        batch_size: int = 16,
    ) -> dict[str, Any]:
        path = Path(pdf_path)
        return self.ingest_pdf_bytes(
            filename=path.name,
            content=path.read_bytes(),
            stock_code_hint=stock_code_hint,
            report_year_hint=report_year_hint,
            session_id=session_id,
            batch_size=batch_size,
        )

    def _process_saved_pdf(
        self,
        *,
        doc_id: str,
        doc_sha256: str,
        filename: str,
        file_path: Path,
        file_size_bytes: int,
        stock_code_hint: str | None,
        report_year_hint: int | None,
        session_id: str,
        batch_size: int,
    ) -> dict[str, Any]:
        # 1. 表格感知 + 单位继承解析
        parsed = parse_pdf_table_aware(file_path, max_pages=400)

        # 2. 跨源财务锚点自动对账（vs DuckDB 949 列权威财务面板）
        recon = self.reconciler.reconcile(
            parsed,
            stock_code_hint=stock_code_hint,
            report_year_hint=report_year_hint,
        )

        # 3. 逐切片执行间接提示词注入扫描与脱敏
        sanitized_chunks: list[dict[str, Any]] = []
        injection_flagged_count = 0
        for ch in parsed.chunks:
            scan = scan_and_sanitize_injection(ch.text)
            if scan.flagged:
                injection_flagged_count += 1
            sanitized_chunks.append(
                {
                    "chunk_index": ch.chunk_index,
                    "page_number": ch.page_number,
                    "injection_flag": scan.flagged,
                    "text": scan.sanitized_text,
                }
            )

        # 4. 物理隔离入库 Milvus `user_uploaded_docs`（小批次 + GPU 互斥锁防 8GB 显存溢出）
        col_name = self.settings.milvus.collections.user_uploaded_docs
        self.retriever.store.ensure_user_uploaded_docs_collection(col_name, recreate=False)

        rows_to_insert: list[dict[str, Any]] = []
        verdict = recon.verification_status
        code_str = recon.stock_code or ""
        year_int = int(recon.report_year or 0)

        for start in range(0, len(sanitized_chunks), batch_size):
            batch = sanitized_chunks[start : start + batch_size]
            texts = [b["text"] for b in batch]
            with self.retriever._gpu_lock:
                emb = self.retriever.embedder.encode(texts, return_sparse=True)

            for i, b in enumerate(batch):
                cit = f"用户上传文档《{filename}》第{b['page_number']}页[{verdict}]"
                rows_to_insert.append(
                    {
                        "chunk_id": f"{doc_id}_c{b['chunk_index']:04d}",
                        "doc_id": doc_id,
                        "session_id": session_id[:64],
                        "filename": truncate_utf8_bytes(filename, 240),
                        "stock_code": code_str[:16],
                        "report_year": year_int,
                        "page_number": int(b["page_number"]),
                        "trust_tier": "L2_USER_UPLOAD",
                        "verification_status": verdict,
                        "injection_flag": bool(b["injection_flag"]),
                        "citation": truncate_utf8_bytes(cit, 500),
                        "text": truncate_utf8_bytes(b["text"], 8000),
                        "dense_vector": emb.dense[i],
                        "sparse_vector": emb.sparse[i] if emb.sparse else {},
                    }
                )

        if rows_to_insert:
            self.retriever.store.insert_batch(col_name, rows_to_insert, batch_size=128)

        record: dict[str, Any] = {
            "doc_id": doc_id,
            "doc_sha256": doc_sha256,
            "filename": filename,
            "file_path": str(file_path),
            "file_size_bytes": file_size_bytes,
            "session_id": session_id,
            "stock_code": recon.stock_code,
            "company_name": recon.company_name,
            "report_year": recon.report_year,
            "page_count": parsed.page_count,
            "chunk_count": len(rows_to_insert),
            "table_count": parsed.table_count,
            "trust_tier": "L2_USER_UPLOAD",
            "verification_status": verdict,
            "injection_flagged_chunks": injection_flagged_count,
            "reconciliation": recon.to_dict(),
            "status": "ready",
            "error_message": "",
            "deduplicated": False,
        }
        self.state_store.upsert_document(record)
        return record

    def delete_document(self, doc_id: str) -> bool:
        """彻底清理指定用户上传文档（同步删除 Milvus 隔离向量、SQLite 记录与本地文件）。"""
        removed = self.state_store.delete_document(doc_id)
        if not removed:
            return False
        col_name = self.settings.milvus.collections.user_uploaded_docs
        self.retriever.store.delete_by_doc_id(col_name, doc_id)
        fpath = Path(removed.get("file_path") or "")
        if fpath.is_file():
            try:
                fpath.unlink()
            except OSError:
                pass
        return True
