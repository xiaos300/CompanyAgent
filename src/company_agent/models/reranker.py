"""Cross-Encoder 精排器（本地 GPU 优先，支持无缝切换 API 或关闭消融）（L3 核心级注释）。

算法原理（为什么在 Bi-Encoder 召回之后还需要 Cross-Encoder Rerank？）：
    - **召回阶段（BGE-M3 Bi-Encoder）**：Query 和 Document 各自独立编码，再算点积相似度。
      优点是速度极快（毫秒级扫全库），缺点是 Query 与 Document 在编码时“互不见面”，缺乏细粒度词级交互。
    - **精排阶段（`bge-reranker-v2-m3` Cross-Encoder）**：将 `[Query, Document]` 拼接成一对序列，
      输入多层 Transformer 做全注意力交叉交互（Cross-Attention），输出一个标量相关性 logit，
      经 `sigmoid` 映射到 `(0, 1)` 概率区间。
    - **工业界黄金组合**：先用 Milvus Hybrid Search 快速粗召回 Top-20/30，再用 Cross-Encoder 精排取 Top-5，
      以极小延迟（~50–120ms）换取显著的 Precision@5 和 MRR 提升！

数据流向：
    `(query, documents)` → `reranker.rerank(query, documents, top_n)` → 按精排分数降序排列的 `list[RerankItem]`。
"""

from __future__ import annotations

import gc
import math
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence

import httpx

from company_agent.config import Settings, get_settings


@dataclass
class RerankItem:
    """精排结果项，保留原始候选索引以便回溯对应的文档元数据。"""

    original_index: int
    score: float
    text: str


class BaseReranker(ABC):
    """Reranker 抽象基类，支持本地 GPU、云端 API 与 NoOp 关闭模式。"""

    @abstractmethod
    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: int | None = None,
    ) -> list[RerankItem]:
        ...

    def unload(self) -> None:
        return None


class LocalCrossEncoderReranker(BaseReranker):
    """基于 transformers 的本地 Cross-Encoder 精排器（默认 `BAAI/bge-reranker-v2-m3`）。"""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: str = "cuda",
        use_fp16: bool = True,
        batch_size: int = 16,
        max_length: int = 1024,
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        self.model_name = model_name
        self.device = device
        self.use_fp16 = use_fp16 and self.device.startswith("cuda")
        self.batch_size = batch_size
        self.max_length = max_length

        dtype = torch.float16 if self.use_fp16 else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name, dtype=dtype)
        self.model.to(self.device)
        self.model.eval()

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: int | None = None,
    ) -> list[RerankItem]:
        """对候选文档执行 Cross-Encoder 交叉打分并按 Sigmoid 相关性降序返回。"""
        import torch

        if not documents:
            return []

        scores: list[float] = []
        pairs = [(query, doc if doc.strip() else " ") for doc in documents]

        with torch.inference_mode():
            for start in range(0, len(pairs), self.batch_size):
                batch_pairs = pairs[start : start + self.batch_size]
                inputs = self.tokenizer(
                    batch_pairs,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                logits = self.model(**inputs, return_dict=True).logits.view(-1).float()
                # 使用 Sigmoid 将任意实数 logit 压缩到 (0, 1)，便于跨查询统一阈值判断（如 CRAG 置信度门槛）
                probs = torch.sigmoid(logits).cpu().tolist()
                scores.extend(float(p) for p in probs)

        ranked = [
            RerankItem(original_index=idx, score=round(sc, 6), text=documents[idx])
            for idx, sc in enumerate(scores)
        ]
        ranked.sort(key=lambda x: x.score, reverse=True)
        return ranked[:top_n] if top_n is not None else ranked

    def unload(self) -> None:
        import torch

        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class APIReranker(BaseReranker):
    """云端 Rerank API 适配器（兼容 SiliconFlow / Jina `/rerank` 接口）。"""

    def __init__(
        self,
        model_name: str,
        base_url: str,
        api_key: str,
        timeout_seconds: int = 60,
    ) -> None:
        if not api_key:
            raise ValueError("APIReranker 需要有效的 API Key，请检查环境变量配置。")
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: int | None = None,
    ) -> list[RerankItem]:
        if not documents:
            return []
        payload = {
            "model": self.model_name,
            "query": query,
            "documents": list(documents),
            "top_n": top_n or len(documents),
        }
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(f"{self.base_url}/rerank", headers=headers, json=payload)
            resp.raise_for_status()
            results = resp.json().get("results", [])

        items = [
            RerankItem(
                original_index=int(r["index"]),
                score=round(float(r["relevance_score"]), 6),
                text=documents[int(r["index"])],
            )
            for r in results
        ]
        items.sort(key=lambda x: x.score, reverse=True)
        return items[:top_n] if top_n is not None else items


class NoOpReranker(BaseReranker):
    """空操作占位精排器：当配置 `RERANKER_BACKEND=disabled` 时保持原始召回顺序，用于消融对照。"""

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: int | None = None,
    ) -> list[RerankItem]:
        n = len(documents)
        items = [
            RerankItem(
                original_index=idx,
                score=round(1.0 / (1.0 + math.log1p(idx)), 6),
                text=doc,
            )
            for idx, doc in enumerate(documents)
        ]
        return items[:top_n] if top_n is not None else items


def create_reranker(settings: Settings | None = None) -> BaseReranker:
    """工厂方法：根据配置返回本地 GPU / 云端 API / 关闭态精排器。"""
    cfg = settings or get_settings()
    backend = cfg.reranker.active_backend
    if backend == "disabled":
        return NoOpReranker()
    if backend == "local":
        local_cfg = cfg.reranker.local
        return LocalCrossEncoderReranker(
            model_name=os.getenv("RERANKER_LOCAL_MODEL", local_cfg.model_name),
            device=os.getenv("RERANKER_DEVICE", local_cfg.device),
            use_fp16=local_cfg.use_fp16,
            batch_size=local_cfg.batch_size,
        )
    api_cfg = cfg.reranker.api
    return APIReranker(
        model_name=os.getenv("RERANKER_API_MODEL", api_cfg.model_name),
        base_url=api_cfg.base_url,
        api_key=os.getenv(api_cfg.api_key_env, ""),
    )
