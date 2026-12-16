"""Minimal JSON-returning clients for the Gemini and Groq free tiers, with failover.

Plain HTTP so no extra dependencies. Keys come from the environment only and are sent in
headers, never in URLs or logs.
"""

import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger("paperqa.llm")

USER_AGENT = "paperqa-portfolio/0.1"
KEY_NAMES = ("GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY")
# Seconds between calls: Gemini is limited by requests/min, Groq by 8k tokens/min.
MIN_INTERVAL = {"gemini": 5.0, "groq": 30.0}
DEFAULT_CHAIN = (
    "gemini:gemini-3.5-flash-lite",
    "gemini:gemini-3.1-flash-lite",
    "groq:openai/gpt-oss-120b",
    "groq:openai/gpt-oss-20b",
    "groq:qwen/qwen3.8-27b",
)


class QuotaExhausted(RuntimeError):
    """No provider in the chain can serve more requests right now."""


def load_env_file(path: Path) -> None:
    """Read only the API key variables from a .env file; existing variables win."""
    for line in path.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
        name, sep, value = line.partition("=")
        name = name.strip().removeprefix("export ").strip()
        value = value.strip().strip("\"'")
        if sep and name in KEY_NAMES and value:
            os.environ.setdefault(name, value)


def api_key(provider: str) -> str | None:
    if provider == "groq":
        return os.environ.get("GROQ_API_KEY")
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def post_json(url: str, headers: dict[str, str], body: dict) -> tuple[int, dict[str, str], str]:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"User-Agent": USER_AGENT, "Content-Type": "application/json", **headers},
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as r:
            return r.status, dict(r.headers), r.read().decode()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers), err.read().decode(errors="replace")
    except OSError as err:  # connection problems are retried like a 503
        return 503, {}, str(err)


def parse_json(text: str) -> Any:
    """Parse a model reply that may be wrapped in a code fence."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    return json.loads(text)


def retry_delay(headers: dict[str, str], body: str, attempt: int) -> float:
    headers = {k.lower(): v for k, v in headers.items()}
    if value := headers.get("retry-after"):
        return float(value) + 1
    if match := re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', body):
        return float(match.group(1)) + 1
    return min(120.0, 10.0 * 2**attempt)


def is_daily_limit(body: str) -> bool:
    return bool(re.search(r"per ?day|PerDay|\(RPD\)|\(TPD\)", body, re.IGNORECASE))


@dataclass
class Reply:
    data: Any
    model: str
    input_tokens: int
    output_tokens: int


class FreeChain:
    """Try each `provider:model` in order, dropping those whose quota runs out."""

    def __init__(
        self,
        chain: tuple[str, ...] = DEFAULT_CHAIN,
        post: Callable = post_json,
        sleep: Callable[[float], None] = time.sleep,
        max_attempts: int = 5,
    ) -> None:
        self.live = [m for m in chain if api_key(m.split(":", 1)[0])]
        if not self.live:
            raise SystemExit("set GROQ_API_KEY or GEMINI_API_KEY (or pass --env-file)")
        self.post, self.sleep, self.max_attempts = post, sleep, max_attempts
        self.last_call: dict[str, float] = {}

    def complete(self, prompt: str) -> Reply:
        while self.live:
            entry = self.live[0]
            if reply := self._try(entry, prompt):
                return reply
            self.live.pop(0)
            log.warning("dropping %s for this run; %d providers left", entry, len(self.live))
        raise QuotaExhausted("all providers are exhausted or failing")

    def _try(self, entry: str, prompt: str) -> Reply | None:
        provider, model = entry.split(":", 1)
        for attempt in range(self.max_attempts):
            wait = self.last_call.get(provider, -1e9) + MIN_INTERVAL[provider] - time.monotonic()
            if wait > 0:
                self.sleep(wait)
            self.last_call[provider] = time.monotonic()
            status, headers, body = self.post(*_request(provider, model, prompt))
            if status == 200:
                try:
                    return _reply(provider, entry, json.loads(body))
                except (KeyError, IndexError, TypeError, ValueError) as err:
                    log.warning("%s returned unusable output: %s", entry, type(err).__name__)
                    continue
            log.warning("%s: HTTP %d %s", entry, status, " ".join(body.split())[:200])
            if status in (401, 403, 404) or (status == 429 and is_daily_limit(body)):
                return None
            self.sleep(retry_delay(headers, body, attempt))
        return None


def _request(provider: str, model: str, prompt: str) -> tuple[str, dict[str, str], dict]:
    key = api_key(provider)
    if provider == "gemini":
        return (
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            {"x-goog-api-key": key},
            {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "responseMimeType": "application/json",
                    "maxOutputTokens": 8000,
                },
            },
        )
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "response_format": {"type": "json_object"},
        "max_completion_tokens": 4000,
    }
    if "gpt-oss" in model:
        body["reasoning_effort"] = "low"
    return (
        "https://api.groq.com/openai/v1/chat/completions",
        {"Authorization": f"Bearer {key}"},
        body,
    )


def _reply(provider: str, entry: str, body: dict) -> Reply:
    if provider == "gemini":
        parts = body["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        usage = body.get("usageMetadata", {})
        tokens = usage.get("promptTokenCount", 0), usage.get("candidatesTokenCount", 0)
    else:
        text = body["choices"][0]["message"]["content"]
        usage = body.get("usage", {})
        tokens = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
    return Reply(parse_json(text), entry, *tokens)
