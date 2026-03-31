from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from typing import Optional, cast

from cadenza.adapters.content_types import serialize_content
from cadenza.adapters.pricing import estimate_cost
from cadenza.adapters.protocol import EmbeddingAdapter, LLMAdapter
from cadenza.adapters.types import EmbedResult, GenerateResult, Message, Usage


def _json_safe(v: object) -> object:
    try:
        json.dumps(v)
        return v
    except Exception:
        return repr(v)


def _llm_cache_key(model: str, messages: list[Message], kwargs: dict) -> str:
    payload = {
        "model": model,
        "messages": [(m.role, serialize_content(m.content)) for m in messages],
        "kwargs": {k: _json_safe(v) for k, v in sorted(kwargs.items())},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _emb_cache_key(model: str, text: str, kwargs: dict) -> str:
    payload = {
        "model": model,
        "text": text,
        "kwargs": {k: _json_safe(v) for k, v in sorted(kwargs.items())},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


class _CachedResponse:
    """Cached LLM response with recorded token usage and latency."""
    __slots__ = ("text", "prompt_tokens", "completion_tokens", "latency_sec")

    def __init__(self, text: str, prompt_tokens: int = 0, completion_tokens: int = 0,
                 latency_sec: float = 0.0):
        self.text = text
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.latency_sec = latency_sec


class InMemoryLLMCache:
    def __init__(self, max_entries: int = 2048) -> None:
        self.max_entries = max_entries
        self._data: OrderedDict[str, _CachedResponse] = OrderedDict()
        self.hits: int = 0

    def get(self, key: str) -> Optional[_CachedResponse]:
        if key in self._data:
            self._data.move_to_end(key)
            self.hits += 1
            return self._data[key]
        return None

    def set(self, key: str, value: _CachedResponse) -> None:
        self._data[key] = value
        self._data.move_to_end(key)
        while len(self._data) > self.max_entries:
            self._data.popitem(last=False)


class InMemoryEmbeddingCache:
    def __init__(self, max_entries: int = 2048) -> None:
        self.max_entries = max_entries
        self._data: OrderedDict[str, list[float]] = OrderedDict()
        self.hits: int = 0

    def get(self, key: str) -> Optional[list[float]]:
        if key in self._data:
            self._data.move_to_end(key)
            self.hits += 1
            return self._data[key]
        return None

    def set(self, key: str, value: list[float]) -> None:
        self._data[key] = value
        self._data.move_to_end(key)
        while len(self._data) > self.max_entries:
            self._data.popitem(last=False)


class CachingLLMAdapter:
    """
    Uses the cache for identical (model, messages, kwargs) combinations.
    If only some entries in a batch are cache hits, only the misses are sent to the inner adapter.
    """

    def __init__(self, inner: LLMAdapter, cache: InMemoryLLMCache) -> None:
        self._inner = inner
        self._cache = cache

    @property
    def model(self) -> str:
        return self._inner.model

    @property
    def max_batch_size(self) -> int:
        return self._inner.max_batch_size

    def generate(self, batch: list[list[Message]], **kwargs) -> GenerateResult:
        if not batch:
            return GenerateResult(outputs=[], usage=Usage(), model=self.model)

        outputs: list[Optional[str]] = [None] * len(batch)
        misses: list[tuple[int, list[Message], str]] = []
        hit_usage = Usage()
        hit_latencies: list[float] = []

        for i, messages in enumerate(batch):
            key = _llm_cache_key(self.model, messages, kwargs)
            cached = self._cache.get(key)
            if cached is not None:
                if isinstance(cached, _CachedResponse):
                    outputs[i] = cached.text
                    hit_usage.prompt_tokens += cached.prompt_tokens
                    hit_usage.completion_tokens += cached.completion_tokens
                    hit_usage.total_tokens += cached.prompt_tokens + cached.completion_tokens
                    hit_latencies.append(cached.latency_sec)
                else:
                    outputs[i] = cached
            else:
                misses.append((i, messages, key))

        miss_usage = Usage()
        all_latencies: list[float] = list(hit_latencies)  # start with cached latencies
        if misses:
            miss_messages = [m for _, m, _ in misses]
            result = self._inner.generate(miss_messages, **kwargs)
            miss_usage = result.usage

            # Per-request token/latency for caching
            n = len(misses)
            avg_prompt = miss_usage.prompt_tokens // max(n, 1)
            avg_completion = miss_usage.completion_tokens // max(n, 1)
            miss_latencies = result.per_request_latencies or []
            avg_latency = (
                sum(miss_latencies) / len(miss_latencies) if miss_latencies
                else 0.0
            )

            for pos, (i, _, key) in enumerate(misses):
                out = result.outputs[pos]
                lat = miss_latencies[pos] if pos < len(miss_latencies) else avg_latency
                outputs[i] = out
                all_latencies.append(lat)
                self._cache.set(key, _CachedResponse(
                    text=out,
                    prompt_tokens=avg_prompt,
                    completion_tokens=avg_completion,
                    latency_sec=lat,
                ))

        # Estimated production batch latency = max(all individual latencies)
        # because parallel execution is bounded by the slowest request.
        estimated_batch_latency = max(all_latencies) if all_latencies else 0.0

        # Combine: real API usage + replayed cached usage.
        # Cost for hits is estimated from cached token counts (not averaged from misses),
        # because production would pay for every request regardless of cache.
        hit_cost = estimate_cost(
            self.model, hit_usage.prompt_tokens, hit_usage.completion_tokens,
        )
        total_usage = Usage(
            prompt_tokens=miss_usage.prompt_tokens + hit_usage.prompt_tokens,
            completion_tokens=miss_usage.completion_tokens + hit_usage.completion_tokens,
            total_tokens=miss_usage.total_tokens + hit_usage.total_tokens,
            requests=len(batch),
            cost=miss_usage.cost + hit_cost,
            estimated_latency_sec=estimated_batch_latency,
        )

        return GenerateResult(outputs=cast(list[str], outputs), usage=total_usage, model=self.model)


class CachingEmbeddingAdapter:
    """
    Uses the cache for identical (model, text, kwargs) combinations.
    If only some entries in a batch are cache hits, only the misses are sent to the inner adapter.
    """

    def __init__(self, inner: EmbeddingAdapter, cache: InMemoryEmbeddingCache) -> None:
        self._inner = inner
        self._cache = cache

    @property
    def model(self) -> str:
        return self._inner.model

    @property
    def max_batch_size(self) -> int:
        return self._inner.max_batch_size

    def embed(self, texts: list[str], **kwargs) -> EmbedResult:
        if not texts:
            return EmbedResult(embeddings=[], usage=Usage(), model=self.model)

        embeddings: list[Optional[list[float]]] = [None] * len(texts)
        misses: list[tuple[int, str, str]] = []
        n_hits = 0

        for i, text in enumerate(texts):
            key = _emb_cache_key(self.model, text, kwargs)
            cached = self._cache.get(key)
            if cached is not None:
                embeddings[i] = cached
                n_hits += 1
            else:
                misses.append((i, text, key))

        miss_usage = Usage()
        if misses:
            miss_texts = [t for _, t, _ in misses]
            result = self._inner.embed(miss_texts, **kwargs)
            miss_usage = result.usage
            for pos, (i, _, key) in enumerate(misses):
                emb = result.embeddings[pos]
                embeddings[i] = emb
                self._cache.set(key, emb)

        # Estimate hit cost: production pays for all requests.
        # Approximate hit tokens from miss average (embeddings don't cache token counts).
        if n_hits > 0 and miss_usage.prompt_tokens > 0 and len(misses) > 0:
            avg_tokens = miss_usage.prompt_tokens // len(misses)
            hit_cost = estimate_cost(self.model, avg_tokens * n_hits)
        else:
            hit_cost = 0.0
        total_usage = Usage(
            prompt_tokens=miss_usage.prompt_tokens + (
                (miss_usage.prompt_tokens // max(len(misses), 1)) * n_hits if misses else 0
            ),
            total_tokens=miss_usage.total_tokens + (
                (miss_usage.total_tokens // max(len(misses), 1)) * n_hits if misses else 0
            ),
            requests=len(texts),
            cost=miss_usage.cost + hit_cost,
        )

        return EmbedResult(embeddings=cast(list[list[float]], embeddings), usage=total_usage, model=self.model)
