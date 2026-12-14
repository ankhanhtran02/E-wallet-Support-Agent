"""Minimal client for Ollama's native chat API (/api/chat).

The native API is used instead of the OpenAI-compatible one because it takes
`think: false`, which turns off Qwen3's reasoning mode: without it a hybrid model
spends hundreds of tokens thinking before every tool call. Models that do not
support the flag are retried without it.

Settings come from the environment so run.sh can set them once:
    MODEL         default qwen3:8b
    OLLAMA_HOST   default 127.0.0.1:11434
    TEMPERATURE   default 0.7 (Qwen3's recommended non-thinking setting, with
                  top_p 0.8 and top_k 20); runs differ through the seed
    NUM_CTX       default 8192
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any

DEFAULT_MODEL = "qwen3:8b"
THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S)


def ollama_url() -> str:
    host = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434")
    if host.startswith("0.0.0.0"):
        host = host.replace("0.0.0.0", "127.0.0.1", 1)
    return host if host.startswith("http") else f"http://{host}"


class LLMError(RuntimeError):
    pass


class OllamaChat:
    def __init__(self, model: str | None = None, temperature: float | None = None,
                 num_ctx: int | None = None, num_predict: int = 1024, think: bool | None = False,
                 timeout: float = 900):
        self.model = model or os.environ.get("MODEL", DEFAULT_MODEL)
        self.temperature = float(os.environ.get("TEMPERATURE", 0.7) if temperature is None else temperature)
        self.num_ctx = int(num_ctx or os.environ.get("NUM_CTX", 8192))
        self.num_predict = num_predict
        self.think = think
        self.timeout = timeout
        self.url = ollama_url() + "/api/chat"

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.load(r)

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
             fmt: dict[str, Any] | str | None = None, seed: int | None = None) -> dict[str, Any]:
        """One model call. Returns {"message", "prompt_tokens", "output_tokens", "seconds"}."""
        options: dict[str, Any] = {"temperature": self.temperature, "top_p": 0.8, "top_k": 20,
                                   "num_ctx": self.num_ctx, "num_predict": self.num_predict}
        if seed is not None:
            options["seed"] = seed
        body: dict[str, Any] = {"model": self.model, "messages": messages, "stream": False, "options": options}
        if tools:
            body["tools"] = tools
        if fmt is not None:
            body["format"] = fmt
        if self.think is not None:
            body["think"] = self.think

        started, last_error = time.time(), None
        for attempt in range(4):
            try:
                data = self._post(body)
                break
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:300]
                if e.code == 400 and "think" in detail and "think" in body:
                    body.pop("think")  # model without a thinking switch
                    continue
                last_error = f"HTTP {e.code}: {detail}"
                if e.code < 500:
                    raise LLMError(last_error) from e
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last_error = str(e)
            time.sleep(2 * (attempt + 1))
        else:
            raise LLMError(f"Ollama call failed: {last_error}")

        msg = data.get("message", {})
        msg.pop("thinking", None)
        if msg.get("content"):
            msg["content"] = THINK_BLOCK.sub("", msg["content"]).strip()
        return {"message": msg, "prompt_tokens": data.get("prompt_eval_count", 0),
                "output_tokens": data.get("eval_count", 0), "seconds": time.time() - started}
