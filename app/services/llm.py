"""
文件说明：OpenAI 兼容的 Chat Completions 客户端（用于 RAG 的答案生成阶段）。
时间：2026-12-31
作者：amx
版本：0.1.0

说明：
1. 未配置 LLM_API_KEY 时视为未启用，RagService 会自动降级为检索摘要模式，保证离线可学习；
2. 兼容 OpenAI、DeepSeek、Ollama、vLLM 等提供 /chat/completions 的服务；
   本地模型不需要密钥时，可把 LLM_API_KEY 设为任意非空占位符（例如 local）。
"""

from __future__ import annotations

from typing import Any

import httpx
from loguru import logger

from app.core.config import Settings
from app.core.exceptions import ExternalServiceError


class LLMService:
    """同步 LLM 客户端；路由函数使用 def，由 FastAPI 放入线程池执行，不会阻塞事件循环。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._api_base = settings.llm_api_base.rstrip("/")
        self._client = httpx.Client(timeout=settings.llm_timeout)

    @property
    def configured(self) -> bool:
        return self.settings.llm_configured

    def chat(self, messages: list[dict[str, str]], *, temperature: float | None = None) -> tuple[str, dict[str, Any] | None]:
        """调用 /chat/completions，返回 (答案文本, token 用量)。"""
        payload = {
            "model": self.settings.llm_model,
            "messages": messages,
            "temperature": self.settings.llm_temperature if temperature is None else temperature,
        }
        headers = {"Content-Type": "application/json"}
        if self.settings.llm_api_key.strip():
            headers["Authorization"] = f"Bearer {self.settings.llm_api_key.strip()}"

        try:
            response = self._client.post(f"{self._api_base}/chat/completions", headers=headers, json=payload)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            body = exc.response.text[:500]
            raise ExternalServiceError(
                f"LLM 服务返回 HTTP {exc.response.status_code}: {body}",
                code="llm_error",
            ) from exc
        except httpx.HTTPError as exc:
            raise ExternalServiceError(f"无法连接 LLM 服务: {exc}", code="llm_error") from exc

        try:
            data = response.json()
            answer = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ExternalServiceError(
                "LLM 服务响应不符合 OpenAI /chat/completions 格式",
                code="llm_error",
            ) from exc

        if not isinstance(answer, str) or not answer.strip():
            raise ExternalServiceError("LLM 返回了空答案", code="llm_error")

        usage = data.get("usage")
        logger.info(
            "LLM 调用成功 model={} prompt_tokens={} completion_tokens={}",
            self.settings.llm_model,
            (usage or {}).get("prompt_tokens"),
            (usage or {}).get("completion_tokens"),
        )
        return answer.strip(), usage if isinstance(usage, dict) else None

    def close(self) -> None:
        self._client.close()
