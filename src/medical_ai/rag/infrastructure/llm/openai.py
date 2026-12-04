from __future__ import annotations

from medical_ai.rag.application.ports import LLMPort


class OpenAiCompatibleLlm(LLMPort):
    """Lazy OpenAI-compatible adapter used only after retrieval succeeds."""

    def __init__(self, *, model: str, api_key: str, base_url: str | None = None, temperature: float = 0.0) -> None:
        self._model = model
        self._api_key = api_key
        self._base_url = base_url
        self._temperature = temperature

    def complete(self, *, prompt: str) -> str:
        from langchain_openai import ChatOpenAI

        response = ChatOpenAI(
            model=self._model,
            api_key=self._api_key,
            base_url=self._base_url,
            temperature=self._temperature,
            request_timeout=30,
        ).invoke(prompt)
        return str(response.content)
