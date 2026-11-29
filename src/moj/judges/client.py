"""Async OpenRouter client with disk caching, retries, and cost accounting.

Every judged sample is cached on disk keyed by (model, messages, params) so
re-runs and multi-arm experiments never re-bill the same judgment.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import diskcache
from openai import APIError, APITimeoutError, AsyncOpenAI, RateLimitError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from moj.config import ARTIFACTS_DIR

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


class EmptyCompletionError(RuntimeError):
    """Model returned no content. Deliberately not in the retry set."""


@dataclass
class Usage:
    """Cumulative token usage per model, for cost curves."""

    prompt_tokens: dict[str, int] = field(default_factory=dict)
    completion_tokens: dict[str, int] = field(default_factory=dict)

    def add(self, model: str, prompt: int, completion: int) -> None:
        self.prompt_tokens[model] = self.prompt_tokens.get(model, 0) + prompt
        self.completion_tokens[model] = self.completion_tokens.get(model, 0) + completion

    def cost(self, prices: dict[str, tuple[float, float]]) -> float:
        """Total $ given {model: ($/1M in, $/1M out)}."""
        total = 0.0
        for m, tok in self.prompt_tokens.items():
            if m in prices:
                total += tok * prices[m][0] / 1e6
        for m, tok in self.completion_tokens.items():
            if m in prices:
                total += tok * prices[m][1] / 1e6
        return total


class JudgeClient:
    def __init__(
        self,
        cache_dir: Path | None = None,
        api_key: str | None = None,
        max_concurrency: int = 16,
    ):
        self._api_key = api_key or os.environ.get("OPENROUTER_API_KEY", "")
        self._client = AsyncOpenAI(base_url=OPENROUTER_BASE_URL, api_key=self._api_key)
        # Judges served from our own vLLM endpoint (Modal) get their own client.
        # Same OpenAI-compatible interface, so nothing downstream changes.
        self._extra_clients: dict[str, AsyncOpenAI] = {}
        self._cache = diskcache.Cache(str(cache_dir or ARTIFACTS_DIR / "judge_cache"))
        self._sem = asyncio.Semaphore(max_concurrency)
        self.usage = Usage()

    def _client_for(self, base_url: str | None) -> AsyncOpenAI:
        if not base_url:
            return self._client
        if base_url not in self._extra_clients:
            self._extra_clients[base_url] = AsyncOpenAI(
                base_url=base_url, api_key=self._api_key or "not-needed"
            )
        return self._extra_clients[base_url]

    @staticmethod
    def _key(
        model: str,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
        base_url: str | None = None,
    ) -> str:
        payload = json.dumps(
            {"m": model, "msgs": messages, "t": temperature, "mt": max_tokens, "u": base_url},
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    @retry(
        retry=retry_if_exception_type((RateLimitError, APITimeoutError, APIError)),
        wait=wait_random_exponential(min=1, max=60),
        stop=stop_after_attempt(6),
        reraise=True,
    )
    async def _call(
        self,
        model: str,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
        base_url: str | None = None,
    ) -> str:
        async with self._sem:
            resp = await self._client_for(base_url).chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        if resp.usage:
            self.usage.add(model, resp.usage.prompt_tokens, resp.usage.completion_tokens)
        choice = resp.choices[0]
        content = choice.message.content
        if content is None:
            # A reasoning model that hit the token cap mid-thought returns no
            # content. That is deterministic, not transient — retrying it just
            # burns the backoff schedule and bills the reasoning tokens again.
            raise EmptyCompletionError(
                f"{model} returned no content (finish_reason={choice.finish_reason}); "
                "raise max_tokens if this is a reasoning model"
            )
        return content

    async def complete(
        self,
        model: str,
        messages: list[dict],
        temperature: float = 0.0,
        max_tokens: int = 1024,
        use_cache: bool = True,
        base_url: str | None = None,
    ) -> str:
        key = self._key(model, messages, temperature, max_tokens, base_url)
        if use_cache and key in self._cache:
            return self._cache[key]
        out = await self._call(model, messages, temperature, max_tokens, base_url)
        self._cache[key] = out
        return out

    async def complete_many(
        self,
        requests: list[tuple[str, list[dict]]],
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> list[str | None]:
        """Gather many (model, messages) calls; failed calls come back as None."""

        async def one(model: str, messages: list[dict]) -> str | None:
            try:
                return await self.complete(model, messages, temperature, max_tokens)
            except Exception:
                return None

        return list(await asyncio.gather(*(one(m, msgs) for m, msgs in requests)))
