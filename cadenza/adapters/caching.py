from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from typing import Optional, cast

from cadenza.adapters.content_types import serialize_content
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


class InMemoryLLMCache:
    def __init__(self, max_entries: int = 2048) -> None:
        self.max_entries = max_entries
        self._data: OrderedDict[str, str] = OrderedDict()
        self.hits: int = 0

    def get(self, key: str) -> Optional[str]:
        if key in self._data:
            self._data.move_to_end(key)
            self.hits += 1
            return self._data[key]
        return None

    def set(self, key: str, value: str) -> None:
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

        for i, messages in enumerate(batch):
            key = _llm_cache_key(self.model, messages, kwargs)
            cached = self._cache.get(key)
            if cached is not None:
                outputs[i] = cached
            else:
                misses.append((i, messages, key))

        total_usage = Usage()
        if misses:
            miss_messages = [m for _, m, _ in misses]
            result = self._inner.generate(miss_messages, **kwargs)
            total_usage = result.usage
            for pos, (i, _, key) in enumerate(misses):
                out = result.outputs[pos]
                outputs[i] = out
                self._cache.set(key, out)

        # Report ALL requests (including cache hits) so that cost/latency
        # estimation in BO reflects production behavior (no cache).
        # Estimate cached request tokens from average of actual calls.
        n_hits = len(batch) - len(misses)
        if n_hits > 0 and total_usage.requests > 0:
            avg_prompt = total_usage.prompt_tokens / total_usage.requests
            avg_completion = total_usage.completion_tokens / total_usage.requests
            total_usage.prompt_tokens += int(avg_prompt * n_hits)
            total_usage.completion_tokens += int(avg_completion * n_hits)
            total_usage.total_tokens = total_usage.prompt_tokens + total_usage.completion_tokens
        total_usage.requests = len(batch)  # all requests, not just misses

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

        for i, text in enumerate(texts):
            key = _emb_cache_key(self.model, text, kwargs)
            cached = self._cache.get(key)
            if cached is not None:
                embeddings[i] = cached
            else:
                misses.append((i, text, key))

        total_usage = Usage()
        if misses:
            miss_texts = [t for _, t, _ in misses]
            result = self._inner.embed(miss_texts, **kwargs)
            total_usage = result.usage
            for pos, (i, _, key) in enumerate(misses):
                emb = result.embeddings[pos]
                embeddings[i] = emb
                self._cache.set(key, emb)

        return EmbedResult(embeddings=cast(list[list[float]], embeddings), usage=total_usage, model=self.model)
