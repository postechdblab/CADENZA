"""Protocol compliance verification tests."""
from __future__ import annotations

import pytest

from cadenza.adapters.registry import ClientRegistry
from cadenza.adapters.types import EmbedResult, GenerateResult, Message, Usage
from tests.adapters.conftest import DummyEmbeddingAdapter, DummyLLMAdapter


class TestLLMAdapterValidation:
    def test_valid_adapter_registers_successfully(self):
        reg = ClientRegistry()
        reg.register_llm("valid", DummyLLMAdapter())  # should not raise

    def test_missing_model_attr_raises_type_error(self):
        class NoModel:
            max_batch_size = 8
            def generate(self, batch, **kwargs): ...

        reg = ClientRegistry()
        with pytest.raises(TypeError, match="model"):
            reg.register_llm("bad", NoModel())

    def test_non_string_model_raises_type_error(self):
        class BadModel:
            model = 123  # not a str
            max_batch_size = 8
            def generate(self, batch, **kwargs): ...

        reg = ClientRegistry()
        with pytest.raises(TypeError, match="model"):
            reg.register_llm("bad", BadModel())

    def test_missing_max_batch_size_raises_type_error(self):
        class NoBatchSize:
            model = "some-model"
            def generate(self, batch, **kwargs): ...

        reg = ClientRegistry()
        with pytest.raises(TypeError, match="max_batch_size"):
            reg.register_llm("bad", NoBatchSize())

    def test_non_int_max_batch_size_raises_type_error(self):
        class BadBatchSize:
            model = "some-model"
            max_batch_size = "32"  # not an int
            def generate(self, batch, **kwargs): ...

        reg = ClientRegistry()
        with pytest.raises(TypeError, match="max_batch_size"):
            reg.register_llm("bad", BadBatchSize())

    def test_missing_generate_method_raises_type_error(self):
        class NoGenerate:
            model = "some-model"
            max_batch_size = 8

        reg = ClientRegistry()
        with pytest.raises(TypeError, match="generate"):
            reg.register_llm("bad", NoGenerate())

    def test_generate_returns_generate_result(self, dummy_llm):
        reg = ClientRegistry()
        reg.register_llm("llm", dummy_llm)
        adapter = reg.get_llm("llm")
        result = adapter.generate([[Message(role="user", content="hi")]])
        assert isinstance(result, GenerateResult)
        assert isinstance(result.outputs, list)
        assert isinstance(result.usage, Usage)
        assert isinstance(result.model, str)


class TestEmbeddingAdapterValidation:
    def test_valid_adapter_registers_successfully(self):
        reg = ClientRegistry()
        reg.register_embedding("valid", DummyEmbeddingAdapter())

    def test_missing_model_attr_raises_type_error(self):
        class NoModel:
            max_batch_size = 8
            def embed(self, texts, **kwargs): ...

        reg = ClientRegistry()
        with pytest.raises(TypeError, match="model"):
            reg.register_embedding("bad", NoModel())

    def test_missing_max_batch_size_raises_type_error(self):
        class NoBatchSize:
            model = "some-model"
            def embed(self, texts, **kwargs): ...

        reg = ClientRegistry()
        with pytest.raises(TypeError, match="max_batch_size"):
            reg.register_embedding("bad", NoBatchSize())

    def test_missing_embed_method_raises_type_error(self):
        class NoEmbed:
            model = "some-model"
            max_batch_size = 8

        reg = ClientRegistry()
        with pytest.raises(TypeError, match="embed"):
            reg.register_embedding("bad", NoEmbed())

    def test_embed_returns_embed_result(self, dummy_emb):
        reg = ClientRegistry()
        reg.register_embedding("emb", dummy_emb)
        adapter = reg.get_embedding("emb")
        result = adapter.embed(["hello world"])
        assert isinstance(result, EmbedResult)
        assert isinstance(result.embeddings, list)
        assert isinstance(result.usage, Usage)
        assert isinstance(result.model, str)


class TestUsageValidation:
    def test_negative_prompt_tokens_raises(self):
        with pytest.raises(ValueError, match="prompt_tokens"):
            Usage(prompt_tokens=-1)

    def test_negative_completion_tokens_raises(self):
        with pytest.raises(ValueError, match="completion_tokens"):
            Usage(completion_tokens=-1)

    def test_negative_total_tokens_raises(self):
        with pytest.raises(ValueError, match="total_tokens"):
            Usage(total_tokens=-1)

    def test_negative_cost_raises(self):
        with pytest.raises(ValueError, match="cost"):
            Usage(cost=-0.001)

    def test_zero_is_valid(self):
        u = Usage()
        assert u.prompt_tokens == 0
        assert u.cost == 0.0

    def test_positive_values_are_valid(self):
        u = Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150, cost=0.005, requests=1)
        assert u.prompt_tokens == 100
        assert u.cost == 0.005
