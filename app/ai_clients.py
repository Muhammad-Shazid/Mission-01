"""Outbound AI clients (Groq and Gemini, both OpenAI-compatible chat completions).

Plain words: this file knows how to send one prompt to a hosted model and get its text answer
back, within a hard time limit, with no retries. It never prints or logs an API key.
Keys come from the environment (Railway variables) or from a local `.env` file.
"""
from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path

import httpx

log = logging.getLogger("night_watch.compiler")

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b,openai/gpt-oss-20b,qwen/qwen3.8-27b"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemini-3.8-flash"
DEFAULT_ATTEMPT_TIMEOUT = 3.8

_ENV_LOADED = False


def load_env_file(path: str | os.PathLike | None = None) -> None:
    """Read KEY=VALUE lines of a local .env into os.environ (setdefault only; real env wins)."""
    global _ENV_LOADED
    if path is None:
        if _ENV_LOADED:
            return
        _ENV_LOADED = True
        path = Path(__file__).resolve().parent.parent / ".env"
    p = Path(path)
    if not p.is_file():
        return
    try:
        lines = p.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


class ProviderError(Exception):
    """One attempt at one provider failed (HTTP error, 429, timeout, bad body)."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


_CLIENT: httpx.AsyncClient | None = None
_CLIENT_LOOP = None


def get_client() -> httpx.AsyncClient:
    """One shared keep-alive client per event loop (no retries; timeouts are set per request)."""
    global _CLIENT, _CLIENT_LOOP
    loop = asyncio.get_running_loop()
    if _CLIENT is None or _CLIENT_LOOP is not loop or _CLIENT.is_closed:
        _CLIENT = httpx.AsyncClient(
            timeout=httpx.Timeout(10.0),
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10, keepalive_expiry=120),
            transport=httpx.AsyncHTTPTransport(retries=0),
        )
        _CLIENT_LOOP = loop
    return _CLIENT


async def close_client() -> None:
    global _CLIENT
    if _CLIENT is not None and not _CLIENT.is_closed:
        await _CLIENT.aclose()
    _CLIENT = None


class OpenAICompatProvider:
    """A chat-completions endpoint. `complete()` returns the assistant's text or raises ProviderError."""

    def __init__(
        self,
        name: str,
        base_url: str,
        model: str,
        api_key: str,
        attempt_timeout: float = DEFAULT_ATTEMPT_TIMEOUT,
        reasoning_effort: str | None = None,
    ):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._key = api_key
        self.attempt_timeout = attempt_timeout
        self.reasoning_effort = reasoning_effort or None

    def __repr__(self) -> str:  # never shows the key
        return f"<Provider {self.name} model={self.model}>"

    def _redact(self, text: str) -> str:
        if self._key:
            text = text.replace(self._key, "***")
        return text

    async def complete(self, system: str, user: str, deadline: float) -> str:
        """One request, bounded by the absolute monotonic deadline. No retries except one
        immediate retry without reasoning_effort if the server rejects that parameter."""
        try:
            return await self._post(system, user, deadline, self.reasoning_effort)
        except ProviderError as e:
            if (
                self.reasoning_effort
                and e.status == 400
                and any(w in str(e).lower() for w in ("reasoning", "thinking"))
                and deadline - time.monotonic() > 0.5
            ):
                log.warning("compiler: %s/%s rejected reasoning_effort; retrying once without it", self.name, self.model)
                self.reasoning_effort = None  # remember for later calls
                return await self._post(system, user, deadline, None)
            raise

    async def _post(self, system: str, user: str, deadline: float, effort: str | None) -> str:
        remaining = deadline - time.monotonic()
        if remaining <= 0.05:
            raise ProviderError("no time left")
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
        if effort:
            body["reasoning_effort"] = effort
        headers = {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"}
        client = get_client()
        try:
            resp = await asyncio.wait_for(
                client.post(
                    f"{self.base_url}/chat/completions",
                    json=body,
                    headers=headers,
                    timeout=httpx.Timeout(remaining, connect=min(remaining, 3.0)),
                ),
                timeout=remaining,
            )
        except (asyncio.TimeoutError, httpx.TimeoutException):
            raise ProviderError("timeout")
        except httpx.HTTPError as e:
            raise ProviderError(self._redact(f"http error: {type(e).__name__}: {e}"))
        if resp.status_code != 200:
            snippet = self._redact(resp.text[:300].replace("\n", " "))
            raise ProviderError(f"HTTP {resp.status_code}: {snippet}", status=resp.status_code)
        try:
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
        except Exception:
            raise ProviderError("response has no choices[0].message.content", status=200)
        if not isinstance(content, str) or not content.strip():
            raise ProviderError("empty content", status=200)
        return content


def _float_env(name: str, default: float) -> float:
    try:
        v = float(os.environ.get(name, "") or default)
        return v if v > 0 else default
    except ValueError:
        return default


def _models(env_name: str, default: str) -> list[str]:
    raw = os.environ.get(env_name, "").strip() or default
    return [m.strip() for m in raw.split(",") if m.strip()]


def build_providers_from_env(only: str | None = None) -> list[OpenAICompatProvider]:
    """Every configured model is one provider. GROQ_MODEL / GEMINI_MODEL may list several models,
    comma-separated. Order: the first model of each provider (AI_PROVIDER_ORDER, default groq,gemini),
    then the remaining models in reverse provider order
    (so with the default the second Gemini model comes before the second Groq model). A provider with no key is skipped.
    `only` = "groq" | "gemini" keeps just that provider's models."""
    load_env_file()
    attempt = _float_env("AI_ATTEMPT_TIMEOUT", DEFAULT_ATTEMPT_TIMEOUT)
    per_kind: dict[str, list[OpenAICompatProvider]] = {}
    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    if groq_key and only in (None, "groq"):
        per_kind["groq"] = [
            OpenAICompatProvider("groq", os.environ.get("GROQ_BASE_URL", "").strip() or GROQ_BASE_URL, m,
                                 groq_key, attempt, os.environ.get("GROQ_REASONING_EFFORT", "low").strip())
            for m in _models("GROQ_MODEL", DEFAULT_GROQ_MODEL)
        ]
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if gemini_key and only in (None, "gemini"):
        per_kind["gemini"] = [
            OpenAICompatProvider("gemini", os.environ.get("GEMINI_BASE_URL", "").strip() or GEMINI_BASE_URL, m,
                                 gemini_key, attempt, os.environ.get("GEMINI_REASONING_EFFORT", "minimal").strip())
            for m in _models("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        ]
    order = [k.strip() for k in (os.environ.get("AI_PROVIDER_ORDER", "") or "groq,gemini").split(",")]
    order = [k for k in order if k in per_kind] + [k for k in per_kind if k not in order]
    providers = [per_kind[k][0] for k in order]
    providers += [p for k in reversed(order) for p in per_kind[k][1:]]
    if not providers:
        log.warning("compiler: no AI provider configured (GROQ_API_KEY / GEMINI_API_KEY empty)")
    else:
        log.info("compiler: provider order %s", [f"{p.name}/{p.model}" for p in providers])
    return providers
