"""CachingLLMAdapter / CachingEmbeddingAdapter tests."""
from __future__ import annotations

import pytest

from cadenza.adapters.caching import (
    CachingEmbeddingAdapter,
    CachingLLMAdapter,
    InMemoryEmbeddingCache,
    InMemoryLLMCache,
)
from cadenza.adapters.types import Message
from tests.adapters.conftest import DummyEmbeddingAdapter, DummyLLMAdapter


def _msg(content: str) -> list[Message]:
    return [Message(role="user", content=content)]


class TestCachingLLMAdapter:
    def test_same_messages_cache_hit(self, dummy_llm):
        cache = InMemoryLLMCache()
        adapter = CachingLLMAdapter(dummy_llm, cache)

        batch = [_msg("hello")]
        first = adapter.generate(batch)
        second = adapter.generate(batch)

        assert dummy_llm.calls == 1
        assert cache.hits == 1
        assert first.outputs == second.outputs

    def test_different_messages_cache_miss(self, dummy_llm):
        cache = InMemoryLLMCache()
        adapter = CachingLLMAdapter(dummy_llm, cache)

        adapter.generate([_msg("hello")])
        adapter.generate([_msg("world")])

        assert dummy_llm.calls == 2
        assert cache.hits == 0

    def test_cache_key_includes_model(self):
        cache = InMemoryLLMCache()
        inner_a = DummyLLMAdapter()
        inner_b = DummyLLMAdapter()
        inner_b.model = "other-model"

        adapter_a = CachingLLMAdapter(inner_a, cache)
        adapter_b = CachingLLMAdapter(inner_b, cache)

        batch = [_msg("hello")]
        adapter_a.generate(batch)
        adapter_b.generate(batch)

        # different models → cache miss → inner called once each
        assert inner_a.calls == 1
        assert inner_b.calls == 1
        assert cache.hits == 0

    def test_cache_key_includes_kwargs(self, dummy_llm):
        cache = InMemoryLLMCache()
        adapter = CachingLLMAdapter(dummy_llm, cache)

        batch = [_msg("hello")]
        adapter.generate(batch, temperature=0.0)
        adapter.generate(batch, temperature=1.0)  # different kwargs → miss

        assert dummy_llm.calls == 2
        assert cache.hits == 0

    def test_same_kwargs_cache_hit(self, dummy_llm):
        cache = InMemoryLLMCache()
        adapter = CachingLLMAdapter(dummy_llm, cache)

        batch = [_msg("hello")]
        adapter.generate(batch, temperature=0.5)
        adapter.generate(batch, temperature=0.5)  # same kwargs → hit

        assert dummy_llm.calls == 1
        assert cache.hits == 1

    def test_partial_cache_hit(self, dummy_llm):
        cache = InMemoryLLMCache()
        adapter = CachingLLMAdapter(dummy_llm, cache)

        # warm up cache with "hello"
        adapter.generate([_msg("hello")])
        assert dummy_llm.calls == 1

        # request hello (cached) + world (miss) together
        result = adapter.generate([_msg("hello"), _msg("world")])

        assert dummy_llm.calls == 2  # only world triggers an additional call
        assert cache.hits == 1
        assert len(result.outputs) == 2

    def test_partial_cache_hit_order(self, dummy_llm):
        cache = InMemoryLLMCache()
        adapter = CachingLLMAdapter(dummy_llm, cache)

        # pre-cache items 0 and 2
        adapter.generate([_msg("msg-0")])
        adapter.generate([_msg("msg-2")])
        dummy_llm.calls = 0  # reset counter

        # request 0, 1, 2 in order → inner called only once (for item 1)
        result = adapter.generate([_msg("msg-0"), _msg("msg-1"), _msg("msg-2")])

        assert dummy_llm.calls == 1
        assert result.outputs[0] == "echo:msg-0"
        assert result.outputs[1] == "echo:msg-1"
        assert result.outputs[2] == "echo:msg-2"

    def test_empty_batch(self, dummy_llm):
        cache = InMemoryLLMCache()
        adapter = CachingLLMAdapter(dummy_llm, cache)
        result = adapter.generate([])
        assert result.outputs == []
        assert dummy_llm.calls == 0

    def test_preserves_model(self, dummy_llm):
        adapter = CachingLLMAdapter(dummy_llm, InMemoryLLMCache())
        assert adapter.model == dummy_llm.model

    def test_preserves_max_batch_size(self, dummy_llm):
        adapter = CachingLLMAdapter(dummy_llm, InMemoryLLMCache())
        assert adapter.max_batch_size == dummy_llm.max_batch_size


class TestInMemoryLLMCacheLRU:
    def test_evicts_oldest_entry(self):
        cache = InMemoryLLMCache(max_entries=2)
        cache.set("a", "val-a")
        cache.set("b", "val-b")
        cache.set("c", "val-c")  # "a" should be evicted
        assert cache.get("a") is None
        assert cache.get("b") == "val-b"
        assert cache.get("c") == "val-c"

    def test_access_refreshes_lru_order(self):
        cache = InMemoryLLMCache(max_entries=2)
        cache.set("a", "val-a")
        cache.set("b", "val-b")
        cache.get("a")         # access "a" to update its recency
        cache.set("c", "val-c")  # "b" should be evicted
        assert cache.get("a") == "val-a"
        assert cache.get("b") is None
        assert cache.get("c") == "val-c"

    def test_hits_counter(self):
        cache = InMemoryLLMCache()
        cache.set("k", "v")
        cache.get("k")
        cache.get("k")
        cache.get("missing")
        assert cache.hits == 2


class TestCachingEmbeddingAdapter:
    def test_same_text_cache_hit(self, dummy_emb):
        cache = InMemoryEmbeddingCache()
        adapter = CachingEmbeddingAdapter(dummy_emb, cache)

        first = adapter.embed(["hello"])
        second = adapter.embed(["hello"])

        assert dummy_emb.calls == 1
        assert cache.hits == 1
        assert first.embeddings == second.embeddings

    def test_different_text_cache_miss(self, dummy_emb):
        cache = InMemoryEmbeddingCache()
        adapter = CachingEmbeddingAdapter(dummy_emb, cache)

        adapter.embed(["hello"])
        adapter.embed(["world"])

        assert dummy_emb.calls == 2
        assert cache.hits == 0

    def test_partial_cache_hit(self, dummy_emb):
        cache = InMemoryEmbeddingCache()
        adapter = CachingEmbeddingAdapter(dummy_emb, cache)

        adapter.embed(["hello"])
        assert dummy_emb.calls == 1

        result = adapter.embed(["hello", "world"])
        assert dummy_emb.calls == 2
        assert cache.hits == 1
        assert len(result.embeddings) == 2

    def test_partial_cache_hit_order(self, dummy_emb):
        cache = InMemoryEmbeddingCache()
        adapter = CachingEmbeddingAdapter(dummy_emb, cache)

        texts = ["text-0", "text-1", "text-2"]
        # pre-cache items 0 and 2
        adapter.embed(["text-0"])
        adapter.embed(["text-2"])
        dummy_emb.calls = 0

        result = adapter.embed(texts)

        assert dummy_emb.calls == 1  # only text-1 is a miss
        expected = [float(sum(ord(c) for c in t) % 1000) for t in texts]
        for i, emb in enumerate(result.embeddings):
            assert emb == [expected[i]], f"index {i} mismatch"

    def test_empty_texts(self, dummy_emb):
        adapter = CachingEmbeddingAdapter(dummy_emb, InMemoryEmbeddingCache())
        result = adapter.embed([])
        assert result.embeddings == []
        assert dummy_emb.calls == 0
