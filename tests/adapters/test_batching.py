"""BatchingLLMAdapter / BatchingEmbeddingAdapter tests."""
from __future__ import annotations

import pytest

from cadenza.adapters.batching import BatchingEmbeddingAdapter, BatchingLLMAdapter
from cadenza.adapters.types import Message
from tests.adapters.conftest import DummyEmbeddingAdapter, DummyLLMAdapter


def _batch(n: int) -> list[list[Message]]:
    """Generates a batch of n unique messages."""
    return [[Message(role="user", content=f"msg-{i}")] for i in range(n)]


def _expected_output(i: int) -> str:
    return f"echo:msg-{i}"


class TestBatchingLLMAdapter:
    def test_within_limit_single_call(self, dummy_llm):
        adapter = BatchingLLMAdapter(dummy_llm)
        result = adapter.generate(_batch(5))  # max_batch_size=8
        assert dummy_llm.calls == 1
        assert len(result.outputs) == 5

    def test_exceeds_limit_splits(self, dummy_llm):
        adapter = BatchingLLMAdapter(dummy_llm)
        result = adapter.generate(_batch(10))  # 8+2
        assert dummy_llm.calls == 2
        assert len(result.outputs) == 10

    def test_results_in_correct_order(self, dummy_llm):
        adapter = BatchingLLMAdapter(dummy_llm)
        result = adapter.generate(_batch(10))
        for i, output in enumerate(result.outputs):
            assert output == _expected_output(i), f"index {i}: expected {_expected_output(i)!r}, got {output!r}"

    def test_usage_summed_across_chunks(self, dummy_llm):
        adapter = BatchingLLMAdapter(dummy_llm)
        result = adapter.generate(_batch(10))  # 8 + 2
        # DummyLLMAdapter: prompt_tokens = 10 * len(batch)
        # chunk1(8) → 80, chunk2(2) → 20
        assert result.usage.prompt_tokens == 100
        assert result.usage.cost == pytest.approx(0.10)

    def test_max_batch_size_1(self):
        inner = DummyLLMAdapter(max_batch_size=1)
        adapter = BatchingLLMAdapter(inner)
        adapter.generate(_batch(5))
        assert inner.calls == 5
        assert inner.batches == [1, 1, 1, 1, 1]

    def test_empty_batch_returns_empty(self, dummy_llm):
        adapter = BatchingLLMAdapter(dummy_llm)
        result = adapter.generate([])
        assert result.outputs == []
        assert dummy_llm.calls == 0

    def test_exact_multiple(self):
        inner = DummyLLMAdapter(max_batch_size=4)
        adapter = BatchingLLMAdapter(inner)
        adapter.generate(_batch(8))  # 4+4
        assert inner.calls == 2
        assert inner.batches == [4, 4]

    def test_with_remainder(self):
        inner = DummyLLMAdapter(max_batch_size=4)
        adapter = BatchingLLMAdapter(inner)
        adapter.generate(_batch(9))  # 4+4+1
        assert inner.calls == 3
        assert inner.batches == [4, 4, 1]

    def test_single_message(self, dummy_llm):
        adapter = BatchingLLMAdapter(dummy_llm)
        result = adapter.generate(_batch(1))
        assert len(result.outputs) == 1
        assert result.outputs[0] == _expected_output(0)

    def test_preserves_model(self, dummy_llm):
        adapter = BatchingLLMAdapter(dummy_llm)
        assert adapter.model == dummy_llm.model

    def test_preserves_max_batch_size(self, dummy_llm):
        adapter = BatchingLLMAdapter(dummy_llm)
        assert adapter.max_batch_size == dummy_llm.max_batch_size


class TestBatchingEmbeddingAdapter:
    def _expected_emb(self, text: str) -> list[float]:
        return [float(sum(ord(c) for c in text) % 1000)]

    def test_within_limit_single_call(self, dummy_emb):
        adapter = BatchingEmbeddingAdapter(dummy_emb)
        result = adapter.embed([f"text-{i}" for i in range(5)])
        assert dummy_emb.calls == 1
        assert len(result.embeddings) == 5

    def test_exceeds_limit_splits(self, dummy_emb):
        adapter = BatchingEmbeddingAdapter(dummy_emb)
        result = adapter.embed([f"text-{i}" for i in range(10)])
        assert dummy_emb.calls == 2
        assert len(result.embeddings) == 10

    def test_results_in_correct_order(self, dummy_emb):
        adapter = BatchingEmbeddingAdapter(dummy_emb)
        texts = [f"text-{i}" for i in range(9)]
        result = adapter.embed(texts)
        for i, emb in enumerate(result.embeddings):
            assert emb == self._expected_emb(texts[i]), f"index {i} mismatch"

    def test_usage_summed_across_chunks(self, dummy_emb):
        adapter = BatchingEmbeddingAdapter(dummy_emb)
        result = adapter.embed([f"t-{i}" for i in range(10)])
        # DummyEmbeddingAdapter: prompt_tokens = len(texts) per call
        # chunk1(8) → 8, chunk2(2) → 2
        assert result.usage.prompt_tokens == 10

    def test_empty_batch_returns_empty(self, dummy_emb):
        adapter = BatchingEmbeddingAdapter(dummy_emb)
        result = adapter.embed([])
        assert result.embeddings == []
        assert dummy_emb.calls == 0

    def test_preserves_model(self, dummy_emb):
        adapter = BatchingEmbeddingAdapter(dummy_emb)
        assert adapter.model == dummy_emb.model
