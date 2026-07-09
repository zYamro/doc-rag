"""OpenAI-compatible chat client.

This wraps a *traditional language model* (chat completions). It is used for
generation / intelligent processing only — never for embeddings. Any provider
exposing an OpenAI-style ``/chat/completions`` endpoint works here
(OpenAI, DeepSeek, Moonshot, GLM, vLLM, Ollama's OpenAI mode, OneAPI, ...).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

from openai import OpenAI

from .config import LLMSettings


class LLMError(RuntimeError):
    """Raised when the chat-completion call fails."""


@dataclass
class ChatMessage:
    role: str  # "system" | "user" | "assistant"
    content: str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


class LLMClient:
    """Thin convenience wrapper around ``openai.OpenAI`` for chat completions."""

    def __init__(self, settings: LLMSettings) -> None:
        self.settings = settings
        self._client = OpenAI(
            base_url=settings.base_url or None,
            api_key=settings.api_key or "missing-key",
            timeout=settings.timeout,
            default_headers=settings.extra_headers or None,
        )

    def chat(
        self,
        prompt: str,
        *,
        system: str | None = None,
        history: list[ChatMessage] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
    ) -> str:
        """Run a single chat completion and return the assistant text."""
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        if history:
            messages.extend(m.to_dict() for m in history)
        messages.append({"role": "user", "content": prompt})

        try:
            resp = self._client.chat.completions.create(
                model=model or self.settings.model,
                messages=messages,
                temperature=self.settings.temperature
                if temperature is None
                else temperature,
                max_tokens=self.settings.max_tokens
                if max_tokens is None
                else max_tokens,
            )
        except Exception as exc:  # noqa: BLE001 - surface a single error type
            raise LLMError(f"Chat completion failed: {exc}") from exc

        text = resp.choices[0].message.content or ""
        return text.strip()

    def chat_stream(
        self,
        prompt: str,
        *,
        system: str | None = None,
        history: list[ChatMessage] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
    ) -> Iterator[str]:
        """Stream a chat completion, yielding text deltas."""
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        if history:
            messages.extend(m.to_dict() for m in history)
        messages.append({"role": "user", "content": prompt})

        try:
            stream = self._client.chat.completions.create(
                model=model or self.settings.model,
                messages=messages,
                temperature=self.settings.temperature
                if temperature is None
                else temperature,
                max_tokens=self.settings.max_tokens
                if max_tokens is None
                else max_tokens,
                stream=True,
            )
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"Chat completion (stream) failed: {exc}") from exc

        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta
