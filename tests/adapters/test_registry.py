"""ClientRegistry tests."""
from __future__ import annotations

import pytest

from cadenza.adapters.registry import ClientRegistry
from tests.adapters.conftest import DummyEmbeddingAdapter, DummyLLMAdapter


class TestLLMRegistration:
    def test_register_and_get(self):
        reg = ClientRegistry()
        adapter = DummyLLMAdapter()
        reg.register_llm("my-llm", adapter)
        assert reg.get_llm("my-llm") is adapter

    def test_get_unknown_raises_key_error(self):
        reg = ClientRegistry()
        with pytest.raises(KeyError, match="not-there"):
            reg.get_llm("not-there")

    def test_overwrite_replaces_adapter(self):
        reg = ClientRegistry()
        old = DummyLLMAdapter()
        new = DummyLLMAdapter()
        reg.register_llm("llm", old)
        reg.register_llm("llm", new)
        assert reg.get_llm("llm") is new

    def test_llm_names(self):
        reg = ClientRegistry()
        reg.register_llm("a", DummyLLMAdapter())
        reg.register_llm("b", DummyLLMAdapter())
        assert set(reg.llm_names()) == {"a", "b"}

    def test_llm_names_empty(self):
        reg = ClientRegistry()
        assert reg.llm_names() == []


class TestEmbeddingRegistration:
    def test_register_and_get(self):
        reg = ClientRegistry()
        adapter = DummyEmbeddingAdapter()
        reg.register_embedding("my-emb", adapter)
        assert reg.get_embedding("my-emb") is adapter

    def test_get_unknown_raises_key_error(self):
        reg = ClientRegistry()
        with pytest.raises(KeyError, match="not-there"):
            reg.get_embedding("not-there")

    def test_overwrite_replaces_adapter(self):
        reg = ClientRegistry()
        old = DummyEmbeddingAdapter()
        new = DummyEmbeddingAdapter()
        reg.register_embedding("emb", old)
        reg.register_embedding("emb", new)
        assert reg.get_embedding("emb") is new

    def test_embedding_names(self):
        reg = ClientRegistry()
        reg.register_embedding("x", DummyEmbeddingAdapter())
        assert reg.embedding_names() == ["x"]


class TestMethodChaining:
    def test_chaining_returns_registry(self):
        reg = ClientRegistry()
        result = reg.register_llm("llm", DummyLLMAdapter())
        assert result is reg

    def test_full_chain(self):
        reg = ClientRegistry()
        llm = DummyLLMAdapter()
        emb = DummyEmbeddingAdapter()
        reg.register_llm("llm", llm).register_embedding("emb", emb)
        assert reg.get_llm("llm") is llm
        assert reg.get_embedding("emb") is emb


class TestRegistryIsolation:
    def test_instances_are_independent(self):
        reg_a = ClientRegistry()
        reg_b = ClientRegistry()
        reg_a.register_llm("shared", DummyLLMAdapter())
        with pytest.raises(KeyError):
            reg_b.get_llm("shared")

    def test_multiple_independent_registries(self):
        registries = [ClientRegistry() for _ in range(3)]
        for i, reg in enumerate(registries):
            reg.register_llm(f"llm-{i}", DummyLLMAdapter())
        # each registry should contain only its own entries
        for i, reg in enumerate(registries):
            assert reg.llm_names() == [f"llm-{i}"]
