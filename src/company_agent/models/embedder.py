"""BGE-M3 本地多路编码器（Dense + Sparse）与云端 API 切换工厂（L3 核心级注释）。

算法原理（为什么直接基于 transformers 实现 BGE-M3？）：
    BGE-M3 本质上是一个 XLM-RoBERTa 骨干网络 + 两个轻量投影头：
    1. **Dense（稠密语义向量，1024 维）**：
       取骨干网络最后一层隐藏状态中 `[CLS]` 位置（索引 0）的向量，再做 L2 归一化。
       归一化后，两个向量的内积（IP）严格等价于余弦相似度，擅长捕捉语义近义词与跨表达检索。
    2. **Sparse（稀疏词法权重，`dict[int, float]`）**：
       将每个 token 的最后一层隐藏状态输入官方预训练线性头 `sparse_linear.pt`（1024 -> 1），
       经过 `ReLU` 过滤负值得到非负词项重要度权重；再排除特殊 token（CLS/SEP/PAD/UNK），
       对同一文本中重复出现的 token_id 取最大权重（Max Pooling）。
       它等价于“可学习的神经网络版 BM25”，对**股票代码（300496）、专有财务科目（商誉减值）、年份**
       等精确词法匹配极其敏感！

工程设计权衡：
    - 直接加载 `AutoModel` + 官方 `sparse_linear.pt` 与 `FlagEmbedding` 数学 100% 等价，
      但彻底避开了 `FlagEmbedding` 对旧版 `transformers/peft/datasets` 的重依赖冲突；
    - 在 8GB RTX 5060 Ti 上通过 `torch.inference_mode()` + `fp16` 混合精度推理，仅占约 1.1GB 显存；
    - 提供 `APIEmbedder` 实现与 `create_embedder()` 工厂，通过修改 `EMBEDDING_BACKEND=api` 即可一键切换云端。

数据流向：
    `texts: list[str]` → `embedder.encode(texts)` → `EmbeddingOutput(dense=N×1024, sparse=list[dict[int, float]])`。
"""

from __future__ import annotations

import gc
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence

import httpx
import numpy as np

from company_agent.config import Settings, get_settings


@dataclass
class EmbeddingOutput:
    """统一向量编码输出：同时承载稠密向量（Dense）与稀疏词法权重（Sparse）。"""

    dense: list[list[float]]
    sparse: list[dict[int, float]]

    @property
    def has_sparse(self) -> bool:
        return any(bool(s) for s in self.sparse)


class BaseEmbedder(ABC):
    """Embedding 编码器抽象基类，保证本地 GPU 与云端 API 对上层完全透明。"""

    @property
    @abstractmethod
    def dense_dim(self) -> int:
        ...

    @abstractmethod
    def encode(
        self,
        texts: Sequence[str],
        *,
        batch_size: int | None = None,
        max_length: int = 1024,
        return_sparse: bool = True,
    ) -> EmbeddingOutput:
        ...

    def unload(self) -> None:
        """可选释放显存/资源接口（本地模型实现，API 模型默认空操作）。"""
        return None


class BGEM3LocalEmbedder(BaseEmbedder):
    """本地 GPU/CPU BGE-M3 原生 Dense + Sparse 联合编码器（L3 核心级）。"""

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: str = "cuda",
        default_batch_size: int = 32,
        normalize_embeddings: bool = True,
        use_fp16: bool = True,
    ) -> None:
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self.default_batch_size = default_batch_size
        self.normalize_embeddings = normalize_embeddings

        # 自动兜底：配置要求 cuda 但机器无可用 GPU 时安全降级到 cpu
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        self.device = device
        self.use_fp16 = use_fp16 and self.device.startswith("cuda")

        # 1. 加载分词器与 XLM-RoBERTa 骨干模型（优先命中 ~/.cache/huggingface 本地缓存）
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        dtype = torch.float16 if self.use_fp16 else torch.float32
        self.model = AutoModel.from_pretrained(model_name, dtype=dtype)
        self.model.to(self.device)
        self.model.eval()
        self._dense_dim = int(self.model.config.hidden_size)

        # 2. 加载官方稀疏词法权重头 sparse_linear.pt（Linear(1024 -> 1)）
        sparse_weight_path = hf_hub_download(repo_id=model_name, filename="sparse_linear.pt")
        sparse_state = torch.load(sparse_weight_path, map_location="cpu", weights_only=True)
        self.sparse_linear = torch.nn.Linear(self._dense_dim, 1)
        self.sparse_linear.load_state_dict(sparse_state)
        self.sparse_linear.to(device=self.device, dtype=dtype)
        self.sparse_linear.eval()

        # 特殊 token 不参与稀疏词法权重输出，避免无意义的 [CLS]/[SEP]/[PAD] 污染倒排索引
        self._unused_tokens = {
            tid
            for tid in (
                self.tokenizer.cls_token_id,
                self.tokenizer.eos_token_id,
                self.tokenizer.pad_token_id,
                self.tokenizer.unk_token_id,
            )
            if tid is not None
        }

    @property
    def dense_dim(self) -> int:
        return self._dense_dim

    def encode(
        self,
        texts: Sequence[str],
        *,
        batch_size: int | None = None,
        max_length: int = 1024,
        return_sparse: bool = True,
    ) -> EmbeddingOutput:
        """分批将文本编码为 Dense 向量与 Sparse 词法权重字典。

        关键参数说明：
            - `batch_size`：RTX 5060 Ti 8GB 显存下，1024 长度建议 16~32，避免显存峰值 OOM；
            - `max_length`：BGE-M3 最长支持 8192 token，但年报 Chunk 均长 ~685 字，设 1024 兼顾完整覆盖与极速推理；
            - `return_sparse`：为 False 时跳过稀疏头计算，用于纯 Dense 消融实验或加速。
        """
        import torch
        import torch.nn.functional as F

        if not texts:
            return EmbeddingOutput(dense=[], sparse=[])

        bs = batch_size or self.default_batch_size
        all_dense: list[list[float]] = []
        all_sparse: list[dict[int, float]] = []

        # 替换空文本防止 tokenizer/pooling 产生 NaN
        safe_texts = [t if (t and t.strip()) else " " for t in texts]

        with torch.inference_mode():
            for start in range(0, len(safe_texts), bs):
                batch_texts = safe_texts[start : start + bs]
                encoded = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(self.device) for k, v in encoded.items()}

                outputs = self.model(**encoded, return_dict=True)
                last_hidden = outputs.last_hidden_state  # shape: [B, L, 1024]

                # --- Dense 向量：取 [CLS]（位置 0）并执行 L2 归一化 ---
                cls_vecs = last_hidden[:, 0].float()
                if self.normalize_embeddings:
                    cls_vecs = F.normalize(cls_vecs, p=2, dim=-1)
                all_dense.extend(cls_vecs.cpu().numpy().tolist())

                # --- Sparse 词法权重：ReLU(Linear(hidden)) + 同 token_id 取最大值 ---
                if return_sparse:
                    token_weights = torch.relu(self.sparse_linear(last_hidden)).squeeze(-1)  # [B, L]
                    input_ids_np = encoded["input_ids"].cpu().numpy()
                    attn_mask_np = encoded["attention_mask"].cpu().numpy()
                    weights_np = token_weights.float().cpu().numpy()

                    for ids_row, mask_row, w_row in zip(input_ids_np, attn_mask_np, weights_np):
                        lexical: dict[int, float] = {}
                        for tid, mask, w in zip(ids_row, mask_row, w_row):
                            if mask == 0 or w <= 0.0:
                                continue
                            tid_int = int(tid)
                            if tid_int in self._unused_tokens:
                                continue
                            w_float = float(w)
                            prev = lexical.get(tid_int)
                            if prev is None or w_float > prev:
                                lexical[tid_int] = round(w_float, 6)
                        all_sparse.append(lexical)
                else:
                    all_sparse.extend({} for _ in batch_texts)

        return EmbeddingOutput(dense=all_dense, sparse=all_sparse)

    def unload(self) -> None:
        """显式卸载模型并回收 CUDA 显存，方便 8GB 显卡在 Embedding 与 Reranker 间安全调度。"""
        import torch

        del self.model
        del self.sparse_linear
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class APIEmbedder(BaseEmbedder):
    """云端 OpenAI-Compatible Embedding API 适配器（用于配置切换至 SiliconFlow/OpenAI 等）。"""

    def __init__(
        self,
        model_name: str,
        base_url: str,
        api_key: str,
        dense_dim: int = 1024,
        default_batch_size: int = 32,
        timeout_seconds: int = 60,
    ) -> None:
        if not api_key:
            raise ValueError("APIEmbedder 需要有效的 API Key，请检查对应环境变量配置。")
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._dense_dim = dense_dim
        self.default_batch_size = default_batch_size
        self.timeout_seconds = timeout_seconds

    @property
    def dense_dim(self) -> int:
        return self._dense_dim

    def encode(
        self,
        texts: Sequence[str],
        *,
        batch_size: int | None = None,
        max_length: int = 1024,
        return_sparse: bool = True,
    ) -> EmbeddingOutput:
        if not texts:
            return EmbeddingOutput(dense=[], sparse=[])

        bs = batch_size or self.default_batch_size
        all_dense: list[list[float]] = []
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

        with httpx.Client(timeout=self.timeout_seconds) as client:
            for start in range(0, len(texts), bs):
                batch = [t[: max_length * 2] if t.strip() else " " for t in texts[start : start + bs]]
                resp = client.post(
                    f"{self.base_url}/embeddings",
                    headers=headers,
                    json={"model": self.model_name, "input": batch},
                )
                resp.raise_for_status()
                data = sorted(resp.json()["data"], key=lambda x: x["index"])
                for item in data:
                    vec = np.asarray(item["embedding"], dtype=np.float32)
                    norm = float(np.linalg.norm(vec))
                    if norm > 0:
                        vec = vec / norm
                    all_dense.append(vec.tolist())

        # 标准 OpenAI /embeddings 接口仅返回 Dense，Sparse 返回空字典以优雅降级
        return EmbeddingOutput(dense=all_dense, sparse=[{} for _ in all_dense])


def create_embedder(settings: Settings | None = None) -> BaseEmbedder:
    """工厂方法：按 `settings.embedding.active_backend` 返回本地或云端编码器。"""
    cfg = settings or get_settings()
    backend = cfg.embedding.active_backend
    if backend == "local":
        local_cfg = cfg.embedding.local
        return BGEM3LocalEmbedder(
            model_name=os.getenv("EMBEDDING_LOCAL_MODEL", local_cfg.model_name),
            device=os.getenv("EMBEDDING_DEVICE", local_cfg.device),
            default_batch_size=local_cfg.batch_size,
            normalize_embeddings=local_cfg.normalize_embeddings,
        )
    api_cfg = cfg.embedding.api
    return APIEmbedder(
        model_name=os.getenv("EMBEDDING_API_MODEL", api_cfg.model_name),
        base_url=api_cfg.base_url,
        api_key=os.getenv(api_cfg.api_key_env, ""),
        dense_dim=cfg.milvus.dense_dim,
    )
