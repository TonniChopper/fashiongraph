"""Ollama backend — local LLM on Apple Silicon (MLX-accelerated).

Talks to a running Ollama server over HTTP. Ollama applies the correct chat
template for whichever model is pulled, so we just send structured messages.

    ollama pull qwen2.5:7b-instruct
    ollama serve   # usually already running
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections.abc import Callable

import requests

from typing import Any

from fg.config import settings
from fg.llm.base import LLM, LLMError, Message

logger: logging.Logger = logging.getLogger(__name__)
_here = threading.local()


def watch(progress: Callable[[int, float], bool | None] | None) -> None:
    """In this thread, stream every answer and call ``progress(tokens so far, seconds)`` as it is written.

    A slow model then shows that it is working, the timeout counts the wait between two tokens rather than the
    whole answer, and ``progress`` returning ``False`` stops the model mid-answer. ``None`` turns it off.
    """
    _here.progress = progress


class OllamaLLM(LLM):
    """Chat LLM backed by a local Ollama server.

    Attributes:
        model: Ollama model tag (e.g. ``"qwen2.5:7b-instruct"``).
        host: Base URL of the Ollama server.
    """

    def __init__(
        self,
        model: str | None = None,
        host: str | None = None,
        timeout: float | None = None,
    ) -> None:
        """Initializes the Ollama backend.

        Args:
            model: Model tag; defaults to ``settings.ollama_model``.
            host: Server URL; defaults to ``settings.ollama_host``.
            timeout: Per-request timeout in seconds.
        """
        self.model: str = model or settings.ollama_model
        self.host: str = (host or settings.ollama_host).rstrip("/")
        self.timeout: float = timeout or settings.ollama_timeout

    def chat(
        self,
        messages: list[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Sends a chat request to ``/api/chat`` and returns the reply.

        Args:
            messages: Ordered chat history.
            temperature: Sampling temperature.
            max_tokens: Max new tokens (mapped to Ollama ``num_predict``).

        Returns:
            The assistant reply text.

        Raises:
            LLMError: On connection errors or non-200 responses.
        """
        payload: dict = {
            "model": self.model,
            "messages": [m.as_dict() for m in messages],
            "stream": False,
            "options": {
                "temperature": (
                    temperature
                    if temperature is not None
                    else settings.llm_temperature
                ),
                "num_predict": (
                    max_tokens
                    if max_tokens is not None
                    else settings.llm_max_tokens
                ),
            },
        }
        try:
            data: dict = self._post(payload)
        except requests.RequestException as exc:
            logger.error("Ollama request failed: %s", exc)
            raise LLMError(f"Ollama request to {self.host} failed: {_why(exc, self.timeout)}") from exc
        text = _no_thinking(data.get("message", {}).get("content", ""))
        if not text and data.get("message", {}).get("thinking"):
            raise LLMError(f"{self.model} spent its whole answer thinking; set FG_OLLAMA_THINK=false")
        return text

    def chat_tools(
        self,
        messages: list[dict],
        tools: list[dict],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict:
        """One chat turn with native tool calling (Ollama ``tools``).

        Args:
            messages: Raw Ollama messages (``role`` may be ``tool``; assistant turns may carry
                ``tool_calls``), so the conversation with tool results can be replayed as is.
            tools: Function schemas; an empty list asks for a plain answer.

        Returns:
            The reply message: ``{"content": str, "tool_calls": [{"function": {"name", "arguments"}}]}``.

        Raises:
            LLMError: On connection errors or a server that refuses tools (older Ollama, model
                without tool support), so the caller can fall back to the text loop.
        """
        payload: dict = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature if temperature is not None else settings.llm_temperature,
                "num_predict": max_tokens if max_tokens is not None else settings.llm_max_tokens,
            },
        }
        if tools:
            payload["tools"] = tools
        try:
            msg = self._post(payload).get("message", {}) or {}
        except requests.RequestException as exc:
            detail = getattr(getattr(exc, "response", None), "text", "") or ""
            raise LLMError(f"Ollama tool call to {self.host} failed: {_why(exc, self.timeout)} {detail[:200]}") from exc
        if msg.get("content"):
            msg["content"] = _no_thinking(msg["content"])
        return msg

    _thinks: bool | None = None          # None: not asked yet whether this model takes the ``think`` switch

    def _post(self, payload: dict) -> dict:
        """POST ``/api/chat`` with thinking switched as configured and the model kept warm for a while.

        A model or an older Ollama that does not know ``think`` refuses it; then it is asked again without it.
        """
        progress = getattr(_here, "progress", None)
        payload = {**payload, "keep_alive": settings.ollama_keep_alive}
        if progress is not None:
            payload["stream"] = True
        if self._thinks is not False:
            payload["think"] = settings.ollama_think

        def send() -> Any:
            if progress is None:
                return requests.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)
            return requests.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout, stream=True)
        resp = send()
        if getattr(resp, "status_code", 200) == 400 and "think" in getattr(resp, "text", "").lower() and "think" in payload:
            self._thinks = False
            payload.pop("think")
            resp = send()
        resp.raise_for_status()
        data = resp.json() if progress is None else _streamed(resp, progress)
        ns = 1e9
        logger.info("%s: read %s tokens in %.0f s, wrote %s in %.0f s%s", self.model, data.get("prompt_eval_count", "?"),
                    (data.get("prompt_eval_duration") or 0) / ns, data.get("eval_count", "?"), (data.get("eval_duration") or 0) / ns,
                    f" (loading took {(data.get('load_duration') or 0) / ns:.0f} s)" if (data.get("load_duration") or 0) > 3 * ns else "")
        return data

    def available(self) -> dict:
        """Whether the server answers and which of the configured models are pulled (for /health)."""
        try:
            resp = requests.get(f"{self.host}/api/tags", timeout=10)
            resp.raise_for_status()
            names = {m.get("name", "") for m in resp.json().get("models", [])}
        except requests.Timeout:                       # it is there, only busy (a large model writing or loading)
            return {"up": True, "busy": True, "chat_model": self.model, "chat_ready": True,
                    "vision_model": settings.ollama_vision_model, "vision_ready": True}
        except requests.RequestException as exc:
            return {"up": False, "error": str(exc)[:200]}
        have = lambda tag: tag in names or f"{tag}:latest" in names or any(n.split(":")[0] == tag for n in names)
        return {"up": True, "models": sorted(names), "chat_model": self.model, "chat_ready": have(self.model),
                "vision_model": settings.ollama_vision_model, "vision_ready": have(settings.ollama_vision_model)}


def _no_thinking(text: str) -> str:
    """The answer without a reasoning model's thinking (qwen3, gemma 4 and others may put it in ``<think>`` tags)."""
    text = re.sub(r"(?s)<think>.*?</think>", "", text or "")
    return re.sub(r"(?s)^.*?</think>", "", text).strip()


def _why(exc: Exception, timeout: float) -> str:
    """What went wrong, said so a person can act on it."""
    if isinstance(exc, requests.Timeout):
        return f"no answer within {timeout:.0f} s (a large model may still be loading; raise FG_OLLAMA_TIMEOUT)"
    if isinstance(exc, requests.ConnectionError):
        return "Ollama does not answer (is `ollama serve` running?)"
    return str(exc)


def _streamed(resp: Any, progress: Callable[[int, float], bool | None]) -> dict:
    """A streamed answer put back together as Ollama's one-piece reply (``message`` plus the timings)."""
    msg: dict = {"role": "assistant", "content": "", "thinking": ""}
    calls: list = []
    last: dict = {}
    n, t0 = 0, time.monotonic()
    try:
        for line in resp.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            m = chunk.get("message") or {}
            msg["content"] += m.get("content") or ""
            msg["thinking"] += m.get("thinking") or ""
            calls += m.get("tool_calls") or []
            n += 1
            if progress(n, time.monotonic() - t0) is False:
                raise LLMError("Stopped.")
            if chunk.get("done"):
                last = chunk
                break
    finally:
        resp.close()                                   # a stopped answer: closing the line makes Ollama stop writing
    if calls:
        msg["tool_calls"] = calls
    return {**last, "message": msg}
