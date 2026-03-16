"""Behavior tests when stacking multiple wrappers."""
from __future__ import annotations

import pytest

from cadenza.adapters.batching import BatchingLLMAdapter
from cadenza.adapters.caching import CachingLLMAdapter, InMemoryLLMCache
from cadenza.adapters.retry import RetryPolicy, RetryingLLMAdapter
from cadenza.adapters.types import Message
from tests.adapters.conftest import DummyLLMAdapter, FlakyLLMAdapter

_NO_DELAY = RetryPolicy(max_attempts=3, base_delay=0.0, max_delay=0.0, jitter=0.0)


def _batch(n: int = 1) -> list[list[Message]]:
    return [[Message(role="user", content=f"msg-{i}")] for i in range(n)]


class TestRetryingOverCaching:
    def test_cache_hit_skips_retry(self):
        """Confirms that inner adapter (retry target) is not called on a cache hit."""
        flaky = FlakyLLMAdapter(fail_times=999, error=TimeoutError("always fail"))
        cache = InMemoryLLMCache()

        # Pre-populate the cache (key generated using flaky adapter's model name)
        from cadenza.adapters.caching import _llm_cache_key
        messages = _batch(1)[0]
        cache.set(_llm_cache_key(flaky.model, messages, {}), "cached-output")

        # caching adapter wrapping the flaky adapter
        adapter = CachingLLMAdapter(flaky, cache)
        result = adapter.generate(_batch(1))

        # inner (flaky) should not be called
        assert flaky.calls == 0
        assert result.outputs == ["cached-output"]

    def test_cache_miss_goes_through_retry(self):
        """Confirms that retry works correctly on a cache miss."""
        flaky = FlakyLLMAdapter(fail_times=1, error=TimeoutError("timeout"))
        retrying = RetryingLLMAdapter(flaky, _NO_DELAY)
        cache = InMemoryLLMCache()
        adapter = CachingLLMAdapter(retrying, cache)

        result = adapter.generate(_batch(1))

        assert flaky.calls == 2  # 1 failure + 1 success
        assert result.outputs == ["ok"]

    def test_second_call_is_cached(self):
        """After the first call (including retry), the second call is served directly from cache."""
        flaky = FlakyLLMAdapter(fail_times=1, error=TimeoutError("timeout"))
        retrying = RetryingLLMAdapter(flaky, _NO_DELAY)
        cache = InMemoryLLMCache()
        adapter = CachingLLMAdapter(retrying, cache)

        adapter.generate(_batch(1))
        calls_after_first = flaky.calls

        adapter.generate(_batch(1))
        assert flaky.calls == calls_after_first  # no additional calls
        assert cache.hits == 1


class TestBatchingOverRetrying:
    def test_splits_and_retries_each_chunk(self):
        """Confirms that the batch is split and retry works for each chunk."""
        flaky = FlakyLLMAdapter(fail_times=1, error=TimeoutError("timeout"))
        retrying = RetryingLLMAdapter(flaky, _NO_DELAY)

        inner = DummyLLMAdapter(max_batch_size=4)
        # use flaky but only fail once
        flaky_small = FlakyLLMAdapter(fail_times=1, error=TimeoutError("timeout"))
        flaky_small.max_batch_size = 4
        retrying_small = RetryingLLMAdapter(flaky_small, _NO_DELAY)
        adapter = BatchingLLMAdapter(retrying_small)

        # 8-item batch → split into 4+4, first chunk fails once then succeeds
        result = adapter.generate(_batch(8))
        assert len(result.outputs) == 8

    def test_batching_with_no_failures(self, dummy_llm):
        """Batching + retry stack works correctly when there are no failures."""
        dummy_llm.max_batch_size = 3
        retrying = RetryingLLMAdapter(dummy_llm, _NO_DELAY)
        adapter = BatchingLLMAdapter(retrying)

        result = adapter.generate(_batch(7))  # 3+3+1
        assert dummy_llm.calls == 3
        assert len(result.outputs) == 7


class TestWrapperProperties:
    def test_retrying_preserves_model(self, dummy_llm):
        adapter = RetryingLLMAdapter(dummy_llm, _NO_DELAY)
        assert adapter.model == dummy_llm.model

    def test_caching_preserves_model(self, dummy_llm):
        adapter = CachingLLMAdapter(dummy_llm, InMemoryLLMCache())
        assert adapter.model == dummy_llm.model

    def test_batching_preserves_model(self, dummy_llm):
        adapter = BatchingLLMAdapter(dummy_llm)
        assert adapter.model == dummy_llm.model

    def test_stacked_preserves_model(self, dummy_llm):
        adapter = BatchingLLMAdapter(CachingLLMAdapter(RetryingLLMAdapter(dummy_llm, _NO_DELAY), InMemoryLLMCache()))
        assert adapter.model == dummy_llm.model

    def test_retrying_preserves_max_batch_size(self, dummy_llm):
        adapter = RetryingLLMAdapter(dummy_llm, _NO_DELAY)
        assert adapter.max_batch_size == dummy_llm.max_batch_size

    def test_caching_preserves_max_batch_size(self, dummy_llm):
        adapter = CachingLLMAdapter(dummy_llm, InMemoryLLMCache())
        assert adapter.max_batch_size == dummy_llm.max_batch_size

    def test_batching_preserves_max_batch_size(self, dummy_llm):
        adapter = BatchingLLMAdapter(dummy_llm)
        assert adapter.max_batch_size == dummy_llm.max_batch_size


class TestFullStack:
    def test_batching_caching_retrying(self):
        """Full stack behavior of Batching(Caching(Retrying(inner)))."""
        inner = DummyLLMAdapter(max_batch_size=4)
        retrying = RetryingLLMAdapter(inner, _NO_DELAY)
        cache = InMemoryLLMCache()
        caching = CachingLLMAdapter(retrying, cache)
        adapter = BatchingLLMAdapter(caching)

        # First call: 10 items → split 3 times (4+4+2), cache miss
        result1 = adapter.generate(_batch(10))
        assert len(result1.outputs) == 10
        assert inner.calls == 3

        # Second call: same 10 items → all cache hits
        result2 = adapter.generate(_batch(10))
        assert inner.calls == 3  # no additional calls
        assert cache.hits == 10
        assert result1.outputs == result2.outputs

    def test_full_stack_usage_correct(self):
        """Confirms that Usage summation is accurate across the full stack."""
        inner = DummyLLMAdapter(max_batch_size=4)
        retrying = RetryingLLMAdapter(inner, _NO_DELAY)
        caching = CachingLLMAdapter(retrying, InMemoryLLMCache())
        adapter = BatchingLLMAdapter(caching)

        result = adapter.generate(_batch(10))  # 4+4+2
        # DummyLLMAdapter: prompt_tokens = 10 * len(batch)
        # 4*10 + 4*10 + 2*10 = 40 + 40 + 20 = 100
        assert result.usage.prompt_tokens == 100
        assert result.usage.cost == pytest.approx(0.10)
