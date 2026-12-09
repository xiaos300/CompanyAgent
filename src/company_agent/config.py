"""中央配置加载器（L2 业务级注释）。

职责：
    1. 统一读取 `configs/settings.yaml` 与 `.env`/系统环境变量（如 `~/.bashrc` 中的 `DEEPSEEK_API_KEY`）；
    2. 通过 Pydantic 做强类型校验与路径绝对化解析，避免不同工作目录下相对路径失效；
    3. 为后续 LLM、Embedding、Reranker 提供“多提供商 / 本地与云端一键切换”的配置契约。

数据流向：
    `configs/settings.yaml` + 系统环境变量 → `get_settings()`（LRU 单例缓存）→ 各业务模块调用。
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SETTINGS_PATH = PROJECT_ROOT / "configs" / "settings.yaml"


class PathsConfig(BaseModel):
    raw_dataset_dir: Path
    annual_reports_dir: Path
    financials_dir: Path
    addresses_dir: Path
    recruitment_dir: Path
    processed_dir: Path
    warehouse_path: Path
    vector_store_dir: Path = Path("data/vector_store")
    methodology_dir: Path
    reports_dir: Path
    tmp_dir: Path

    def resolve_all(self, root: Path = PROJECT_ROOT) -> "PathsConfig":
        resolved: dict[str, Path] = {}
        for name, val in self.model_dump().items():
            p = Path(val)
            resolved[name] = p if p.is_absolute() else (root / p)
        return PathsConfig(**resolved)


class DuckDBConfig(BaseModel):
    memory_limit: str = "2GB"
    threads: int = 4
    temp_directory: Path = Path("data/tmp/duckdb_spill")

    def resolve_temp_dir(self, root: Path = PROJECT_ROOT) -> Path:
        p = Path(self.temp_directory)
        return p if p.is_absolute() else (root / p)


class MilvusCollectionsConfig(BaseModel):
    annual_reports_raw: str = "annual_reports_raw"
    annual_reports_cleaned: str = "annual_reports_cleaned"
    methodology_kb: str = "methodology_kb"
    financial_metrics_dict: str = "financial_metrics_dict"
    user_uploaded_docs: str = "user_uploaded_docs"


class MilvusConfig(BaseModel):
    """Milvus 配置（支持本地 Milvus Lite 单文件或远程 Milvus Server URI）。"""

    uri: str = "data/vector_store/company_agent_milvus.db"
    token: str = ""
    dense_dim: int = 1024
    collections: MilvusCollectionsConfig = Field(default_factory=MilvusCollectionsConfig)

    def resolve_uri(self, root: Path = PROJECT_ROOT) -> str:
        # 优先支持 COMPANY_AGENT_MILVUS_URI（兼容本地 .db 与远程 http://，避免与 pymilvus 内置 MILVUS_URI 环境变量冲突），
        # 其次支持 MILVUS_URI（如 MILVUS_URI=http://localhost:19530 切至 Docker Standalone）
        effective_uri = (
            os.getenv("COMPANY_AGENT_MILVUS_URI")
            or os.getenv("MILVUS_URI")
            or self.uri
        ).strip()
        if effective_uri.startswith(("http://", "https://")):
            return effective_uri
        p = Path(effective_uri)
        resolved = p if p.is_absolute() else (root / p)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        return str(resolved)

    def resolve_token(self) -> str:
        return os.getenv("MILVUS_TOKEN", self.token)


class LLMProviderConfig(BaseModel):
    base_url: str
    model: str
    reasoner_model: str | None = None
    api_key_env: str

    def get_api_key(self) -> str:
        return os.getenv(self.api_key_env, "")


class LLMConfig(BaseModel):
    default_provider: str = "deepseek"
    temperature: float = 0.1
    max_tokens: int = 4096
    timeout_seconds: int = 120
    providers: dict[str, LLMProviderConfig] = Field(default_factory=dict)

    @property
    def active_provider_name(self) -> str:
        return os.getenv("LLM_PROVIDER", self.default_provider)

    def get_provider(self, name: str | None = None) -> LLMProviderConfig:
        key = name or self.active_provider_name
        if key not in self.providers:
            raise KeyError(f"Unknown LLM provider '{key}'. Available: {list(self.providers)}")
        cfg = self.providers[key].model_copy()
        # Allow env overrides for base_url / model (e.g., DEEPSEEK_MODEL, DEEPSEEK_BASE_URL)
        prefix = key.upper()
        if env_url := os.getenv(f"{prefix}_BASE_URL"):
            cfg.base_url = env_url
        if env_model := os.getenv(f"{prefix}_MODEL"):
            cfg.model = env_model
        return cfg


class LocalEmbeddingConfig(BaseModel):
    model_name: str = "BAAI/bge-m3"
    device: str = "cuda"
    batch_size: int = 32
    normalize_embeddings: bool = True


class APIEmbeddingConfig(BaseModel):
    provider: str = "siliconflow"
    model_name: str = "BAAI/bge-m3"
    base_url: str = "https://api.siliconflow.cn/v1"
    api_key_env: str = "SILICONFLOW_API_KEY"


class EmbeddingConfig(BaseModel):
    backend: Literal["local", "api"] = "local"
    local: LocalEmbeddingConfig = Field(default_factory=LocalEmbeddingConfig)
    api: APIEmbeddingConfig = Field(default_factory=APIEmbeddingConfig)

    @property
    def active_backend(self) -> Literal["local", "api"]:
        val = os.getenv("EMBEDDING_BACKEND", self.backend).lower()
        return "api" if val == "api" else "local"


class LocalRerankerConfig(BaseModel):
    model_name: str = "BAAI/bge-reranker-v2-m3"
    device: str = "cuda"
    use_fp16: bool = True
    batch_size: int = 16


class APIRerankerConfig(BaseModel):
    provider: str = "siliconflow"
    model_name: str = "BAAI/bge-reranker-v2-m3"
    base_url: str = "https://api.siliconflow.cn/v1"
    api_key_env: str = "SILICONFLOW_API_KEY"


class RerankerConfig(BaseModel):
    backend: Literal["local", "api", "disabled"] = "local"
    local: LocalRerankerConfig = Field(default_factory=LocalRerankerConfig)
    api: APIRerankerConfig = Field(default_factory=APIRerankerConfig)

    @property
    def active_backend(self) -> Literal["local", "api", "disabled"]:
        val = os.getenv("RERANKER_BACKEND", self.backend).lower()
        if val in ("local", "api", "disabled"):
            return val  # type: ignore[return-value]
        return self.backend


class Settings(BaseModel):
    project: dict[str, Any] = Field(default_factory=dict)
    paths: PathsConfig
    duckdb: DuckDBConfig = Field(default_factory=DuckDBConfig)
    milvus: MilvusConfig = Field(default_factory=MilvusConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)


@lru_cache(maxsize=1)
def get_settings(config_path: Path = DEFAULT_SETTINGS_PATH) -> Settings:
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    with open(config_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    settings = Settings(**raw)
    settings.paths = settings.paths.resolve_all(PROJECT_ROOT)
    return settings
