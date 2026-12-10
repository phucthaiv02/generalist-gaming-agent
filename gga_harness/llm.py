"""OpenAI-compatible chat client (stdlib only, so it runs offline on Kaggle without extra wheels).

The same client talks to the OpenAI API and to a local SGLang / vLLM server. Provider differences:
* openai: ``max_completion_tokens``, optional ``reasoning_effort``; temperature only when set.
* local:  ``max_tokens``, Qwen chat-template switches (``enable_thinking``), greedy actor decoding.
Unsupported parameters reported by the server (HTTP 400) are dropped once and the call is retried.
"""
from __future__ import annotations

import base64
import io
import json
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

from PIL import Image

from .config import LLMEndpoint

_THINK_RE = re.compile(r"(?s)<think>.*?</think>")


def image_data_url(im: Image.Image, quality: int = 85) -> str:
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def user_message(images: list[Image.Image], text: str, quality: int = 85) -> dict:
    content: list[dict] = [{"type": "image_url", "image_url": {"url": image_data_url(im, quality)}}
                           for im in images]
    content.append({"type": "text", "text": text})
    return {"role": "user", "content": content}


class LLMStats:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.calls = self.errors = 0
        self.prompt_tokens = self.cached_tokens = self.completion_tokens = 0
        self.seconds = 0.0

    def add(self, usage: dict, seconds: float) -> None:
        with self.lock:
            self.calls += 1
            self.seconds += seconds
            self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
            self.completion_tokens += int(usage.get("completion_tokens") or 0)
            details = usage.get("prompt_tokens_details") or {}
            self.cached_tokens += int(details.get("cached_tokens") or 0)

    def summary(self) -> dict:
        with self.lock:
            avg = self.seconds / self.calls if self.calls else 0.0
            return dict(calls=self.calls, errors=self.errors, avg_s=round(avg, 2),
                        prompt=self.prompt_tokens, cached=self.cached_tokens, completion=self.completion_tokens)


class ChatResult:
    def __init__(self, text: str, reasoning: str, finish: str, usage: dict, seconds: float):
        self.text, self.reasoning, self.finish, self.usage, self.seconds = text, reasoning, finish, usage, seconds

    @property
    def size(self) -> int:
        return int(self.usage.get("prompt_tokens") or 0) + int(self.usage.get("completion_tokens") or 0)


class ChatClient:
    def __init__(self, ep: LLMEndpoint):
        self.ep = ep
        self.stats = LLMStats()
        self._dropped: set[str] = set()

    # ------------------------------------------------------------------------------------------
    def _body(self, messages: list[dict], max_tokens: int | None, stop: list[str] | None,
              thinking: bool | None, thinking_budget: int | None = None) -> dict:
        ep = self.ep
        think = ep.thinking if thinking is None else thinking
        n = int(max_tokens or ep.max_tokens)
        body: dict[str, Any] = {"model": ep.model, "messages": messages}
        if ep.provider == "local":
            budget = ep.thinking_budget if thinking_budget is None else int(thinking_budget)
            body["max_tokens"] = n + (budget if think else 0)
            body["chat_template_kwargs"] = {"enable_thinking": bool(think), "preserve_thinking": True}
            body["skip_special_tokens"] = True
            if ep.temperature is not None:
                body["temperature"] = ep.temperature
                if ep.temperature == 0.0:
                    body.update(top_p=1.0, top_k=1)
                else:
                    body.update(top_p=0.95, top_k=20)
            if stop:
                body["stop"] = stop
        else:
            body["max_completion_tokens"] = n
            if ep.temperature is not None:
                body["temperature"] = ep.temperature
            if ep.reasoning_effort:
                body["reasoning_effort"] = ep.reasoning_effort
            if stop and not ep.reasoning_effort:
                body["stop"] = stop
        for k in self._dropped:
            body.pop(k, None)
        return body

    def _post(self, body: dict, timeout: float) -> dict:
        url = self.ep.base_url.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.ep.api_key and self.ep.api_key != "none":
            headers["Authorization"] = f"Bearer {self.ep.api_key}"
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    def chat(self, messages: list[dict], *, max_tokens: int | None = None, stop: list[str] | None = None,
             thinking: bool | None = None, timeout: float | None = None,
             thinking_budget: int | None = None) -> ChatResult:
        """``thinking_budget`` overrides the endpoint's reasoning allowance for this call (local models only)."""
        t0 = time.time()
        body = self._body(messages, max_tokens, stop, thinking, thinking_budget)
        for attempt in range(3):
            try:
                data = self._post(body, timeout or self.ep.timeout_s)
                break
            except urllib.error.HTTPError as e:
                detail = ""
                try:
                    detail = e.read().decode(errors="replace")[:500]
                except Exception:
                    pass
                bad = [k for k in ("reasoning_effort", "temperature", "stop", "top_k", "top_p",
                                   "chat_template_kwargs", "skip_special_tokens")
                       if k in body and k in detail]
                if e.code == 400 and bad and attempt < 2:
                    for k in bad:   # the server does not know this parameter: drop it for good
                        self._dropped.add(k)
                        body.pop(k, None)
                    continue
                if e.code in (429, 500, 502, 503) and attempt < 2:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                with self.stats.lock:
                    self.stats.errors += 1
                raise RuntimeError(f"HTTP {e.code}: {detail}") from e
            except Exception:
                with self.stats.lock:
                    self.stats.errors += 1
                raise
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        raw = msg.get("content") or ""
        if isinstance(raw, list):   # some servers return content parts
            raw = "".join(p.get("text", "") for p in raw if isinstance(p, dict))
        reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
        m = re.search(r"(?s)<think>(.*?)</think>", raw)
        if m and not reasoning:
            reasoning = m.group(1).strip()
        text = _THINK_RE.sub("", raw).strip()
        usage = data.get("usage") or {}
        dt = time.time() - t0
        self.stats.add(usage, dt)
        return ChatResult(text, reasoning, choice.get("finish_reason") or "", usage, dt)

    def health(self, timeout: float = 2.0) -> bool:
        """True when the server answers (local servers expose /health; for hosted APIs assume yes)."""
        if self.ep.provider != "local":
            return True
        root = re.sub(r"/v1/?$", "", self.ep.base_url.rstrip("/"))
        try:
            with urllib.request.urlopen(root + "/health", timeout=timeout) as r:
                return r.status == 200
        except Exception:
            return False


class Worker:
    """One background request at a time (the game must never wait for the model)."""

    def __init__(self) -> None:
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.current: Future | None = None
        self.tag: Any = None
        self.started: float = 0.0

    def busy(self) -> bool:
        return self.current is not None and not self.current.done()

    def submit(self, fn, *args, tag: Any = None, started: float = 0.0, **kw) -> Future:
        self.current = self.pool.submit(fn, *args, **kw)
        self.tag, self.started = tag, started
        return self.current

    def take(self):
        """(result, exception, tag, started) of a finished request, or None while running / idle."""
        f = self.current
        if f is None or not f.done():
            return None
        self.current = None
        try:
            return f.result(), None, self.tag, self.started
        except Exception as e:  # noqa: BLE001
            return None, e, self.tag, self.started
