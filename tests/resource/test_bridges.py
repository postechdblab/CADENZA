"""LLMAdapterResource / EmbeddingAdapterResource bridge tests."""
from __future__ import annotations

import pandas as pd
import pytest

from cadenza.adapters.types import EmbedResult, GenerateResult, Message, Usage
from cadenza.resource.bridges import (
    EmbResourceInput,
    EmbResourceOutput,
    EmbeddingAdapterResource,
    LLMAdapterResource,
    LLMResourceInput,
    LLMResourceOutput,
)
from cadenza.resource.base_resource import BaseAPIResource


# ---------------------------------------------------------------------------
# Dummy adapters (defined inline, not reused from adapters/conftest.py)
# ---------------------------------------------------------------------------


class SimpleLLMAdapter:
    """Text echo adapter."""

    model = "simple-llm"
    max_batch_size = 8

    def generate(self, batch, **kwargs):
        outputs = [f"response:{msgs[-1].content}" for msgs in batch]
        usage = Usage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            cost=0.01,
            requests=len(batch),
        )
        return GenerateResult(outputs=outputs, usage=usage, model=self.model)


class SimpleEmbAdapter:
    """Deterministic 1-dimensional embedding adapter."""

    model = "simple-emb"
    max_batch_size = 8

    def embed(self, texts, **kwargs):
        embeddings = [[float(len(t))] for t in texts]
        usage = Usage(prompt_tokens=len(texts), total_tokens=len(texts), cost=0.0, requests=1)
        return EmbedResult(embeddings=embeddings, usage=usage, model=self.model)


# ---------------------------------------------------------------------------
# LLMAdapterResource tests
# ---------------------------------------------------------------------------


class TestLLMAdapterResource:
    def setup_method(self):
        self.adapter = SimpleLLMAdapter()
        self.resource = LLMAdapterResource(self.adapter)

    def test_name_equals_adapter_model(self):
        assert self.resource.name == "simple-llm"

    def test_is_initialized_immediately(self):
        """Adapter is already ready, so initialization completes immediately."""
        assert self.resource._is_initialized is True

    def test_is_api_resource(self):
        assert isinstance(self.resource, BaseAPIResource)

    def test_input_schema(self):
        assert self.resource.input_schema is LLMResourceInput

    def test_output_schema(self):
        assert self.resource.output_schema is LLMResourceOutput

    def test_predict_batch_single_row(self):
        df = pd.DataFrame({"text": ["hello"]})
        result = self.resource.predict_batch(df)
        assert isinstance(result, pd.DataFrame)
        assert "response" in result.columns
        assert result["response"].iloc[0] == "response:hello"

    def test_predict_batch_multiple_rows(self):
        df = pd.DataFrame({"text": ["a", "b", "c"]})
        result = self.resource.predict_batch(df)
        assert len(result) == 3
        assert list(result["response"]) == ["response:a", "response:b", "response:c"]

    def test_predict_batch_list_of_dicts(self):
        result = self.resource.predict_batch([{"text": "x"}, {"text": "y"}])
        assert list(result["response"]) == ["response:x", "response:y"]

    def test_predict_batch_empty_returns_empty_df(self):
        result = self.resource.predict_batch([])
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0

    def test_unload_is_noop(self):
        """unload() is a no-op because this is a BaseAPIResource."""
        self.resource.unload()
        assert self.resource._is_initialized is True

    def test_description_contains_model_name(self):
        assert "simple-llm" in self.resource.description

    def test_index_alignment(self):
        df = pd.DataFrame({"text": ["a", "b"]}, index=[5, 10])
        result = self.resource.predict_batch(df)
        assert list(result.index) == [5, 10]


# ---------------------------------------------------------------------------
# EmbeddingAdapterResource tests
# ---------------------------------------------------------------------------


class TestEmbeddingAdapterResource:
    def setup_method(self):
        self.adapter = SimpleEmbAdapter()
        self.resource = EmbeddingAdapterResource(self.adapter)

    def test_name_equals_adapter_model(self):
        assert self.resource.name == "simple-emb"

    def test_is_initialized_immediately(self):
        assert self.resource._is_initialized is True

    def test_is_api_resource(self):
        assert isinstance(self.resource, BaseAPIResource)

    def test_input_schema(self):
        assert self.resource.input_schema is EmbResourceInput

    def test_output_schema(self):
        assert self.resource.output_schema is EmbResourceOutput

    def test_predict_batch_returns_embedding_column(self):
        df = pd.DataFrame({"text": ["hello"]})
        result = self.resource.predict_batch(df)
        assert "embedding" in result.columns
        emb = result["embedding"].iloc[0]
        assert isinstance(emb, list)
        assert emb == [5.0]  # len("hello") = 5

    def test_predict_batch_multiple_rows(self):
        df = pd.DataFrame({"text": ["a", "bb", "ccc"]})
        result = self.resource.predict_batch(df)
        assert len(result) == 3
        lengths = [row[0] for row in result["embedding"]]
        assert lengths == [1.0, 2.0, 3.0]

    def test_predict_batch_empty(self):
        result = self.resource.predict_batch([])
        assert len(result) == 0

    def test_unload_is_noop(self):
        self.resource.unload()
        assert self.resource._is_initialized is True

    def test_index_alignment(self):
        df = pd.DataFrame({"text": ["x", "y"]}, index=[100, 200])
        result = self.resource.predict_batch(df)
        assert list(result.index) == [100, 200]


# ---------------------------------------------------------------------------
# Accumulation statistics tests
# ---------------------------------------------------------------------------


class TestLLMUsageAccumulation:
    def setup_method(self):
        self.adapter = SimpleLLMAdapter()
        self.resource = LLMAdapterResource(self.adapter)

    def test_initial_accumulated_cost_is_zero(self):
        assert self.resource._accumulated_cost_usd == 0.0

    def test_initial_accumulated_tokens_are_zero(self):
        assert self.resource._accumulated_prompt_tokens == 0
        assert self.resource._accumulated_completion_tokens == 0

    def test_accumulated_cost_after_call(self):
        df = pd.DataFrame({"text": ["hello"]})
        self.resource.predict_batch(df)
        # SimpleLLMAdapter returns cost=0.01 per call
        assert self.resource._accumulated_cost_usd == pytest.approx(0.01)

    def test_accumulated_tokens_after_call(self):
        df = pd.DataFrame({"text": ["hello"]})
        self.resource.predict_batch(df)
        assert self.resource._accumulated_prompt_tokens == 10
        assert self.resource._accumulated_completion_tokens == 5

    def test_accumulation_across_multiple_calls(self):
        df = pd.DataFrame({"text": ["a"]})
        self.resource.predict_batch(df)
        self.resource.predict_batch(df)
        # cost=0.01 × 2, tokens = 10×2 prompt, 5×2 completion
        assert self.resource._accumulated_cost_usd == pytest.approx(0.02)
        assert self.resource._accumulated_prompt_tokens == 20
        assert self.resource._accumulated_completion_tokens == 10

    def test_runtime_accumulates_after_call(self):
        df = pd.DataFrame({"text": ["hello"]})
        self.resource.predict_batch(df)
        assert self.resource._accumulated_runtime_seconds > 0.0


class TestEmbeddingUsageAccumulation:
    def setup_method(self):
        self.adapter = SimpleEmbAdapter()
        self.resource = EmbeddingAdapterResource(self.adapter)

    def test_initial_accumulated_cost_is_zero(self):
        assert self.resource._accumulated_cost_usd == 0.0

    def test_accumulated_cost_after_call(self):
        df = pd.DataFrame({"text": ["hello", "world"]})
        self.resource.predict_batch(df)
        # SimpleEmbAdapter returns cost=0.0
        assert self.resource._accumulated_cost_usd == 0.0

    def test_accumulated_prompt_tokens_after_call(self):
        df = pd.DataFrame({"text": ["a", "b"]})
        self.resource.predict_batch(df)
        # SimpleEmbAdapter returns prompt_tokens=len(texts)=2
        assert self.resource._accumulated_prompt_tokens == 2

    def test_runtime_accumulates_after_call(self):
        df = pd.DataFrame({"text": ["hello"]})
        self.resource.predict_batch(df)
        assert self.resource._accumulated_runtime_seconds > 0.0
