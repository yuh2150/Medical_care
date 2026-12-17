from __future__ import annotations

from medical_ai.rag.application.ports import LLMPort
from medical_ai.rag.infrastructure.openai_config import openai_base_url


class OpenAiCompatibleLlm(LLMPort):
    """Lazy OpenAI-compatible adapter used only after retrieval succeeds."""

    def __init__(self, *, model: str, api_key: str, base_url: str | None = None, temperature: float = 0.0, timeout_seconds: int = 60) -> None:
        self._model = model
        self._api_key = api_key
        self._base_url = openai_base_url(base_url) if base_url else None
        self._temperature = temperature
        self._timeout_seconds = timeout_seconds
        self._client = None

    def _get_client(self):
        if self._client is None:
            from langchain_openai import ChatOpenAI

            self._client = ChatOpenAI(
                model=self._model,
                api_key=self._api_key,
                base_url=self._base_url,
                temperature=self._temperature,
                max_tokens=512,
                request_timeout=self._timeout_seconds,
                max_retries=0,
            )
        return self._client

    def close(self) -> None:
        self._client = None

    def complete(self, *, prompt: str) -> str:
        from openai import OpenAIError

        try:
            response = self._get_client().invoke(prompt)
        except (OpenAIError, ValueError):
            raise RuntimeError("LLM gateway request failed; no fallback was attempted") from None
        return str(response.content)
