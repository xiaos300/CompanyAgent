"""多提供商 LLM 统一客户端封装（L2 业务级注释）。

核心职责：
    1. 屏蔽不同云端/本地大模型提供商（DeepSeek / Qwen / OpenAI / SiliconFlow / Ollama）的接入差异，
       统一复用 OpenAI-Compatible Chat Completions 协议；
    2. 密钥严格从系统环境变量（如 `~/.bashrc` 中的 `DEEPSEEK_API_KEY`）或 `.env` 读取，绝不硬编码、绝不打印明文；
    3. 统一记录 Token 消耗与推理延迟（`latency_ms`），直接服务于 Phase 5 的成本与耗时量化评测。

数据流向：
    `Settings.llm` → `create_llm_client()` → `LLMClient.chat()` / `stream_chat()` → `LLMResponse`。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Iterator

from openai import OpenAI

from company_agent.config import LLMProviderConfig, Settings, get_settings


@dataclass
class LLMResponse:
    """结构化 LLM 响应对象，携带文本结果与可观测性指标。"""

    content: str
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    reasoning_content: str | None = None


class LLMClient:
    """多提供商 OpenAI-Compatible 大模型统一调用客户端。"""

    def __init__(
        self,
        provider_name: str,
        provider_cfg: LLMProviderConfig,
        default_temperature: float = 0.1,
        default_max_tokens: int = 4096,
        timeout_seconds: int = 120,
    ) -> None:
        self.provider_name = provider_name
        self.provider_cfg = provider_cfg
        self.default_temperature = default_temperature
        self.default_max_tokens = default_max_tokens
        self.timeout_seconds = timeout_seconds

        api_key = provider_cfg.get_api_key()
        # Ollama 本地部署允许空 Key，使用占位字符串满足 OpenAI SDK 校验
        if not api_key and provider_name == "ollama":
            api_key = "ollama-local"
        if not api_key:
            raise ValueError(
                f"未检测到环境变量 `{provider_cfg.api_key_env}`。"
                f"请确认已在 ~/.bashrc 导出或配置至项目根目录 .env 文件。"
            )

        self._client = OpenAI(
            api_key=api_key,
            base_url=provider_cfg.base_url,
            timeout=timeout_seconds,
        )

    def _resolve_model(self, use_reasoner: bool = False, model_override: str | None = None) -> str:
        if model_override:
            return model_override
        if use_reasoner and self.provider_cfg.reasoner_model:
            return self.provider_cfg.reasoner_model
        return self.provider_cfg.model

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
        use_reasoner: bool = False,
        model_override: str | None = None,
    ) -> LLMResponse:
        """执行同步对话补全并返回带 Token 与耗时统计的结构化结果。"""
        model_name = self._resolve_model(use_reasoner=use_reasoner, model_override=model_override)
        kwargs: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "max_tokens": max_tokens or self.default_max_tokens,
        }
        # DeepSeek Reasoner 等推理模型不支持自定义 temperature，需按模型特征跳过
        if not use_reasoner:
            kwargs["temperature"] = self.default_temperature if temperature is None else temperature
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        t0 = time.perf_counter()
        resp = self._client.chat.completions.create(**kwargs)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        choice = resp.choices[0].message
        usage = resp.usage
        reasoning = getattr(choice, "reasoning_content", None)
        return LLMResponse(
            content=(choice.content or "").strip(),
            provider=self.provider_name,
            model=model_name,
            prompt_tokens=int(usage.prompt_tokens) if usage else 0,
            completion_tokens=int(usage.completion_tokens) if usage else 0,
            total_tokens=int(usage.total_tokens) if usage else 0,
            latency_ms=latency_ms,
            reasoning_content=reasoning,
        )

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        use_reasoner: bool = False,
        model_override: str | None = None,
    ) -> Iterator[str]:
        """流式输出文本增量块，供 Phase 5 FastAPI SSE 实时推送前端。"""
        model_name = self._resolve_model(use_reasoner=use_reasoner, model_override=model_override)
        kwargs: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "max_tokens": max_tokens or self.default_max_tokens,
            "stream": True,
        }
        if not use_reasoner:
            kwargs["temperature"] = self.default_temperature if temperature is None else temperature

        stream = self._client.chat.completions.create(**kwargs)
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


def create_llm_client(
    settings: Settings | None = None,
    provider: str | None = None,
) -> LLMClient:
    """根据配置创建指定提供商的 LLMClient（默认使用 `configs/settings.yaml` 中的 active provider）。"""
    cfg = settings or get_settings()
    provider_name = provider or cfg.llm.active_provider_name
    provider_cfg = cfg.llm.get_provider(provider_name)
    return LLMClient(
        provider_name=provider_name,
        provider_cfg=provider_cfg,
        default_temperature=cfg.llm.temperature,
        default_max_tokens=cfg.llm.max_tokens,
        timeout_seconds=cfg.llm.timeout_seconds,
    )
