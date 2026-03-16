"""RetryingLLMAdapter / RetryingEmbeddingAdapter tests."""
from __future__ import annotations

from unittest.mock import patch

import pytest

from cadenza.adapters.retry import RetryPolicy, RetryingEmbeddingAdapter, RetryingLLMAdapter
from cadenza.adapters.types import Message
from tests.adapters.conftest import (
    DummyEmbeddingAdapter,
    DummyLLMAdapter,
    FlakyEmbeddingAdapter,
    FlakyLLMAdapter,
)

_NO_DELAY = RetryPolicy(max_attempts=3, base_delay=0.0, max_delay=0.0, jitter=0.0)


def _batch(n: int = 1) -> list[list[Message]]:
    return [[Message(role="user", content=f"msg-{i}")] for i in range(n)]


class _StatusError(Exception):
    def __init__(self, status_code: int, msg: str = "error"):
        super().__init__(msg)
        self.status_code = status_code


class TestRetryingLLMAdapter:
    def test_success_first_try(self, dummy_llm):
        adapter = RetryingLLMAdapter(dummy_llm, _NO_DELAY)
        result = adapter.generate(_batch())
        assert dummy_llm.calls == 1
        assert result.outputs == ["echo:msg-0"]

    def test_retry_then_success(self):
        inner = FlakyLLMAdapter(fail_times=2, error=TimeoutError("timeout"))
        adapter = RetryingLLMAdapter(inner, _NO_DELAY)
        result = adapter.generate(_batch())
        assert inner.calls == 3
        assert result.outputs == ["ok"]

    def test_retryable_429(self):
        inner = FlakyLLMAdapter(fail_times=1, error=_StatusError(429, "rate limited"))
        adapter = RetryingLLMAdapter(inner, _NO_DELAY)
        result = adapter.generate(_batch())
        assert inner.calls == 2
        assert result.outputs == ["ok"]

    def test_retryable_503(self):
        inner = FlakyLLMAdapter(fail_times=1, error=_StatusError(503, "service unavailable"))
        adapter = RetryingLLMAdapter(inner, _NO_DELAY)
        result = adapter.generate(_batch())
        assert inner.calls == 2

    def test_retryable_timeout(self):
        inner = FlakyLLMAdapter(fail_times=1, error=TimeoutError("timed out"))
        adapter = RetryingLLMAdapter(inner, _NO_DELAY)
        result = adapter.generate(_batch())
        assert inner.calls == 2

    def test_retryable_connection_error(self):
        inner = FlakyLLMAdapter(fail_times=1, error=ConnectionError("conn reset"))
        adapter = RetryingLLMAdapter(inner, _NO_DELAY)
        result = adapter.generate(_batch())
        assert inner.calls == 2

    def test_non_retryable_400(self):
        inner = FlakyLLMAdapter(fail_times=99, error=_StatusError(400, "bad request"))
        adapter = RetryingLLMAdapter(inner, _NO_DELAY)
        with pytest.raises(_StatusError):
            adapter.generate(_batch())
        assert inner.calls == 1

    def test_non_retryable_401(self):
        inner = FlakyLLMAdapter(fail_times=99, error=_StatusError(401, "unauthorized"))
        adapter = RetryingLLMAdapter(inner, _NO_DELAY)
        with pytest.raises(_StatusError):
            adapter.generate(_batch())
        assert inner.calls == 1

    def test_non_retryable_content_filter(self):
        inner = FlakyLLMAdapter(fail_times=99, error=RuntimeError("content filter triggered"))
        adapter = RetryingLLMAdapter(inner, _NO_DELAY)
        with pytest.raises(RuntimeError, match="content filter"):
            adapter.generate(_batch())
        assert inner.calls == 1

    def test_non_retryable_policy_violation(self):
        inner = FlakyLLMAdapter(fail_times=99, error=RuntimeError("safety policy violation"))
        adapter = RetryingLLMAdapter(inner, _NO_DELAY)
        with pytest.raises(RuntimeError, match="policy"):
            adapter.generate(_batch())
        assert inner.calls == 1

    def test_max_attempts_exceeded_raises_last_exception(self):
        err = TimeoutError("always fails")
        inner = FlakyLLMAdapter(fail_times=999, error=err)
        policy = RetryPolicy(max_attempts=3, base_delay=0.0, max_delay=0.0, jitter=0.0)
        adapter = RetryingLLMAdapter(inner, policy)
        with pytest.raises(TimeoutError):
            adapter.generate(_batch())
        assert inner.calls == 3

    def test_custom_should_retry_callback(self):
        class SentinelError(Exception):
            pass

        never_retry = lambda exc, attempt: False
        inner = FlakyLLMAdapter(fail_times=1, error=SentinelError("custom"))
        policy = RetryPolicy(max_attempts=3, base_delay=0.0, max_delay=0.0, jitter=0.0, should_retry=never_retry)
        adapter = RetryingLLMAdapter(inner, policy)
        with pytest.raises(SentinelError):
            adapter.generate(_batch())
        assert inner.calls == 1  # no retry

    def test_custom_should_retry_always_retries(self):
        always_retry = lambda exc, attempt: True
        inner = FlakyLLMAdapter(fail_times=2, error=_StatusError(400, "bad"))  # originally non-retryable
        policy = RetryPolicy(max_attempts=3, base_delay=0.0, max_delay=0.0, jitter=0.0, should_retry=always_retry)
        adapter = RetryingLLMAdapter(inner, policy)
        result = adapter.generate(_batch())
        assert inner.calls == 3
        assert result.outputs == ["ok"]

    def test_backoff_sleep_is_called(self):
        inner = FlakyLLMAdapter(fail_times=2, error=TimeoutError("timeout"))
        policy = RetryPolicy(max_attempts=3, base_delay=1.0, max_delay=10.0, jitter=0.0)
        adapter = RetryingLLMAdapter(inner, policy)
        with patch("cadenza.adapters.retry.time.sleep") as mock_sleep:
            adapter.generate(_batch())
        assert mock_sleep.call_count == 2  # 2 failures → 2 sleep calls

    def test_preserves_model(self, dummy_llm):
        adapter = RetryingLLMAdapter(dummy_llm, _NO_DELAY)
        assert adapter.model == dummy_llm.model

    def test_preserves_max_batch_size(self, dummy_llm):
        adapter = RetryingLLMAdapter(dummy_llm, _NO_DELAY)
        assert adapter.max_batch_size == dummy_llm.max_batch_size


class TestRetryingEmbeddingAdapter:
    def test_success_first_try(self, dummy_emb):
        adapter = RetryingEmbeddingAdapter(dummy_emb, _NO_DELAY)
        result = adapter.embed(["hello"])
        assert dummy_emb.calls == 1
        assert len(result.embeddings) == 1

    def test_retry_then_success(self):
        inner = FlakyEmbeddingAdapter(fail_times=1, error=TimeoutError("timeout"))
        adapter = RetryingEmbeddingAdapter(inner, _NO_DELAY)
        result = adapter.embed(["hello"])
        assert inner.calls == 2
        assert result.embeddings == [[1.0]]

    def test_non_retryable_content_filter(self):
        inner = FlakyEmbeddingAdapter(fail_times=99, error=RuntimeError("content filter blocked"))
        adapter = RetryingEmbeddingAdapter(inner, _NO_DELAY)
        with pytest.raises(RuntimeError, match="content filter"):
            adapter.embed(["hello"])
        assert inner.calls == 1

    def test_max_attempts_exceeded(self):
        inner = FlakyEmbeddingAdapter(fail_times=999, error=ConnectionError("down"))
        policy = RetryPolicy(max_attempts=2, base_delay=0.0, max_delay=0.0, jitter=0.0)
        adapter = RetryingEmbeddingAdapter(inner, policy)
        with pytest.raises(ConnectionError):
            adapter.embed(["hello"])
        assert inner.calls == 2

    def test_preserves_model(self, dummy_emb):
        adapter = RetryingEmbeddingAdapter(dummy_emb, _NO_DELAY)
        assert adapter.model == dummy_emb.model
