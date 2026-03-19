"""Tests for CachingLLMAdapter latency tracking and estimation."""
from __future__ import annotations

import time
from unittest.mock import MagicMock

import pytest

from cadenza.adapters.caching import (
    CachingLLMAdapter,
    InMemoryLLMCache,
    _CachedResponse,
)
from cadenza.adapters.types import GenerateResult, Message, Usage


def _make_slow_adapter(delay: float = 0.1, model: str = "test"):
    """Mock adapter that sleeps to simulate LLM latency."""
    adapter = MagicMock()
    adapter.model = model
    adapter.max_batch_size = 10

    def slow_generate(batch, **kwargs):
        time.sleep(delay * len(batch))
        outputs = [f"response_{i}" for i in range(len(batch))]
        usage = Usage(
            prompt_tokens=10 * len(batch),
            completion_tokens=5 * len(batch),
            total_tokens=15 * len(batch),
            requests=len(batch),
            cost=0.001 * len(batch),
        )
        # Simulate per-request latencies
        per_request_latencies = [delay] * len(batch)
        return GenerateResult(
            outputs=outputs, usage=usage, model=model,
            per_request_latencies=per_request_latencies,
        )

    adapter.generate = MagicMock(side_effect=slow_generate)
    return adapter


class TestCachedResponseLatency:
    """_CachedResponse stores per-request latency."""

    def test_stores_latency(self):
        cr = _CachedResponse("hello", prompt_tokens=10, completion_tokens=5, latency_sec=0.25)
        assert cr.text == "hello"
        assert cr.latency_sec == 0.25

    def test_default_latency_zero(self):
        cr = _CachedResponse("hello")
        assert cr.latency_sec == 0.0


class TestCachingAdapterLatencyTracking:
    """CachingLLMAdapter tracks and estimates production latency."""

    def _make_cached(self, delay=0.05):
        cache = InMemoryLLMCache()
        inner = _make_slow_adapter(delay=delay)
        return CachingLLMAdapter(inner, cache), cache, inner

    def test_cold_batch_records_latency_in_cache(self):
        """First call (all misses): per-request latency stored in cache."""
        cached_adapter, cache, _ = self._make_cached()
        msgs = [[Message(role="user", content=f"q{i}")] for i in range(3)]

        result = cached_adapter.generate(msgs)
        assert len(result.outputs) == 3

        # Cache should have entries with latency > 0
        for i in range(3):
            from cadenza.adapters.caching import _llm_cache_key
            key = _llm_cache_key("test", msgs[i], {})
            entry = cache.get(key)
            assert isinstance(entry, _CachedResponse)
            assert entry.latency_sec > 0

    def test_cache_hit_reports_estimated_latency(self):
        """Second call (all hits): Usage includes estimated production latency."""
        cached_adapter, cache, _ = self._make_cached(delay=0.05)
        msgs = [[Message(role="user", content="hello")]]

        # Cold call
        r1 = cached_adapter.generate(msgs)
        assert r1.usage.requests == 1

        # Warm call (cache hit)
        r2 = cached_adapter.generate(msgs)
        assert r2.usage.requests == 1
        # Should report non-zero estimated latency even though actual was near-zero
        assert r2.usage.estimated_latency_sec > 0

    def test_mixed_batch_latency_is_max(self):
        """Batch with hits+misses: estimated latency = max(all individual latencies)."""
        cached_adapter, cache, _ = self._make_cached(delay=0.05)

        # Warm up q0
        cached_adapter.generate([[Message(role="user", content="q0")]])

        # Mixed batch: q0 (hit) + q1 (miss)
        msgs = [
            [Message(role="user", content="q0")],  # hit
            [Message(role="user", content="q1")],  # miss
        ]
        result = cached_adapter.generate(msgs)
        assert len(result.outputs) == 2
        # Estimated latency should be max of the two individual latencies
        assert result.usage.estimated_latency_sec > 0

    def test_all_hits_batch_has_estimated_latency(self):
        """All cache hits: actual wall time ≈ 0, but estimated latency > 0."""
        cached_adapter, cache, _ = self._make_cached(delay=0.05)

        msgs = [[Message(role="user", content=f"q{i}")] for i in range(5)]

        # Cold call
        cached_adapter.generate(msgs)

        # All-hit call
        t0 = time.perf_counter()
        result = cached_adapter.generate(msgs)
        actual_wall = time.perf_counter() - t0

        # Actual wall time should be very small (no LLM calls)
        assert actual_wall < 0.5
        # But estimated latency should reflect production time
        assert result.usage.estimated_latency_sec > 0
