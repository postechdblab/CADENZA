"""BaseResource behavior tests."""
from __future__ import annotations

import threading
from typing import Any, List, Type

import pandas as pd
import pytest
from pydantic import Field

from cadenza.resource.base_resource import BaseAPIResource, BaseResource, DictCompatibleModel
from tests.resource.conftest import DummyAPIResource, DummyInput, DummyOutput, DummyResource


# ---------------------------------------------------------------------------
# DictCompatibleModel
# ---------------------------------------------------------------------------


class TestDictCompatibleModel:
    def test_getitem_field(self):
        m = DummyInput(text="hello")
        assert m["text"] == "hello"

    def test_getitem_missing_key_raises(self):
        m = DummyInput(text="hello")
        with pytest.raises(KeyError):
            _ = m["nonexistent"]

    def test_get_existing_key(self):
        m = DummyInput(text="hello")
        assert m.get("text") == "hello"

    def test_get_missing_returns_default(self):
        m = DummyInput(text="hello")
        assert m.get("nonexistent", 42) == 42

    def test_get_missing_returns_none_by_default(self):
        m = DummyInput(text="hello")
        assert m.get("nonexistent") is None


# ---------------------------------------------------------------------------
# Basic properties
# ---------------------------------------------------------------------------


class TestBaseResourceProperties:
    def test_name(self, dummy_resource):
        assert dummy_resource.name == "dummy-resource"

    def test_initial_not_initialized(self, dummy_resource):
        assert dummy_resource._is_initialized is False

    def test_initial_device_is_cpu(self, dummy_resource):
        assert dummy_resource.device == -1

    def test_input_schema(self, dummy_resource):
        assert dummy_resource.input_schema is DummyInput

    def test_output_schema(self, dummy_resource):
        assert dummy_resource.output_schema is DummyOutput

    def test_description_contains_base(self, dummy_resource):
        desc = dummy_resource.description
        assert "dummy local resource" in desc

    def test_description_contains_schema_info(self, dummy_resource):
        desc = dummy_resource.description
        assert "Input Schema" in desc
        assert "Output Schema" in desc
        assert "text" in desc
        assert "result" in desc


# ---------------------------------------------------------------------------
# Lazy Init
# ---------------------------------------------------------------------------


class TestLazyInit:
    def test_initialize_on_first_model_access(self, dummy_resource):
        assert not dummy_resource._is_initialized
        _ = dummy_resource.model
        assert dummy_resource._is_initialized

    def test_load_count_increments_once(self, dummy_resource):
        _ = dummy_resource.model
        _ = dummy_resource.model
        assert dummy_resource.load_count == 1

    def test_explicit_initialize(self, dummy_resource):
        dummy_resource.initialize()
        assert dummy_resource._is_initialized
        assert dummy_resource.load_count == 1

    def test_double_initialize_is_idempotent(self, dummy_resource):
        dummy_resource.initialize()
        dummy_resource.initialize()
        assert dummy_resource.load_count == 1


# ---------------------------------------------------------------------------
# Unload
# ---------------------------------------------------------------------------


class TestUnload:
    def test_unload_resets_state(self, dummy_resource):
        dummy_resource.initialize()
        dummy_resource.unload()
        assert dummy_resource._model is None
        assert dummy_resource._is_initialized is False

    def test_model_access_after_unload_reinitializes(self, dummy_resource):
        dummy_resource.initialize()
        dummy_resource.unload()
        _ = dummy_resource.model
        assert dummy_resource._is_initialized
        assert dummy_resource.load_count == 2

    def test_api_resource_unload_is_noop(self, dummy_api_resource):
        assert dummy_api_resource._is_initialized is True
        dummy_api_resource.unload()
        # API resource: no state change
        assert dummy_api_resource._is_initialized is True


# ---------------------------------------------------------------------------
# predict_batch: input formats
# ---------------------------------------------------------------------------


class TestPredictBatchInputFormats:
    def test_dataframe_input(self, dummy_resource):
        df = pd.DataFrame({"text": ["a", "b"]})
        result = dummy_resource.predict_batch(df)
        assert isinstance(result, pd.DataFrame)
        assert list(result["result"]) == ["a_processed", "b_processed"]

    def test_list_of_dicts_input(self, dummy_resource):
        result = dummy_resource.predict_batch([{"text": "x"}, {"text": "y"}])
        assert list(result["result"]) == ["x_processed", "y_processed"]

    def test_single_dict_input(self, dummy_resource):
        result = dummy_resource.predict_batch({"text": "hello"})
        assert list(result["result"]) == ["hello_processed"]

    def test_columnar_dict_input(self, dummy_resource):
        result = dummy_resource.predict_batch({"text": ["p", "q"]})
        assert list(result["result"]) == ["p_processed", "q_processed"]

    def test_empty_dataframe_returns_empty(self, dummy_resource):
        df = pd.DataFrame({"text": []})
        result = dummy_resource.predict_batch(df)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0
        assert "result" in result.columns

    def test_empty_list_returns_empty(self, dummy_resource):
        result = dummy_resource.predict_batch([])
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0


# ---------------------------------------------------------------------------
# Index alignment
# ---------------------------------------------------------------------------


class TestIndexAlignment:
    def test_output_index_matches_input_index(self, dummy_resource):
        df = pd.DataFrame({"text": ["a", "b", "c"]}, index=[10, 20, 30])
        result = dummy_resource.predict_batch(df)
        assert list(result.index) == [10, 20, 30]

    def test_list_input_resets_index(self, dummy_resource):
        result = dummy_resource.predict_batch([{"text": "a"}, {"text": "b"}])
        assert list(result.index) == [0, 1]


# ---------------------------------------------------------------------------
# Batch size chunking
# ---------------------------------------------------------------------------


class TestBatchSizeChunking:
    def test_batch_size_respected(self):
        """If rm.get_batch_size() returns 2, 3 inputs are split into chunks of 2+1."""

        class MockRM:
            def get_batch_size(self):
                return 2

        resource = DummyResource()
        resource.rm = MockRM()

        calls: List[int] = []
        original_impl = resource._predict_batch_impl

        def tracking_impl(inputs):
            calls.append(len(inputs))
            return original_impl(inputs)

        resource._predict_batch_impl = tracking_impl  # type: ignore[method-assign]
        resource.initialize()

        df = pd.DataFrame({"text": ["a", "b", "c"]})
        resource.predict_batch(df)

        assert calls == [2, 1]


# ---------------------------------------------------------------------------
# Validation errors
# ---------------------------------------------------------------------------


class TestValidationErrors:
    def test_invalid_input_raises_value_error(self, dummy_resource):
        # Missing text field causes Pydantic validation failure
        with pytest.raises(ValueError, match="Input validation failed"):
            dummy_resource.predict_batch([{"wrong_field": "oops"}])

    def test_output_length_mismatch_raises(self):
        class BadResource(BaseResource[DummyInput, DummyOutput]):
            @property
            def input_schema(self):
                return DummyInput

            @property
            def output_schema(self):
                return DummyOutput

            @property
            def base_description(self):
                return "bad"

            def _load_model(self):
                return None

            def _predict_batch_impl(self, inputs):
                return []  # intentionally return empty list

        res = BadResource(name="bad")
        res.initialize()
        with pytest.raises(ValueError, match="output length mismatch"):
            res.predict_batch([{"text": "a"}])


# ---------------------------------------------------------------------------
# Output column order
# ---------------------------------------------------------------------------


class TestOutputColumnOrder:
    def test_output_columns_ordered_by_schema(self, dummy_resource):
        df = pd.DataFrame({"text": ["hello"]})
        result = dummy_resource.predict_batch(df)
        # output_schema has only result field, so it must be the first column
        assert result.columns[0] == "result"


# ---------------------------------------------------------------------------
# Runtime accumulation
# ---------------------------------------------------------------------------


class TestRuntimeAccumulation:
    def test_initial_runtime_is_zero(self, dummy_resource):
        assert dummy_resource._accumulated_runtime_seconds == 0.0

    def test_runtime_accumulates_after_predict_batch(self, dummy_resource):
        dummy_resource.initialize()
        dummy_resource.predict_batch([{"text": "a"}])
        assert dummy_resource._accumulated_runtime_seconds > 0.0

    def test_runtime_accumulates_across_multiple_calls(self, dummy_resource):
        dummy_resource.initialize()
        dummy_resource.predict_batch([{"text": "a"}])
        first = dummy_resource._accumulated_runtime_seconds
        dummy_resource.predict_batch([{"text": "b"}])
        assert dummy_resource._accumulated_runtime_seconds >= first

    def test_empty_input_does_not_add_runtime(self, dummy_resource):
        dummy_resource.initialize()
        dummy_resource.predict_batch([])
        assert dummy_resource._accumulated_runtime_seconds == 0.0

    def test_api_resource_also_accumulates_runtime(self, dummy_api_resource):
        dummy_api_resource.predict_batch([{"text": "a"}])
        assert dummy_api_resource._accumulated_runtime_seconds > 0.0


# ---------------------------------------------------------------------------
# get_tool_definition
# ---------------------------------------------------------------------------


class TestGetToolDefinition:
    def test_returns_function_type(self, dummy_resource):
        defn = dummy_resource.get_tool_definition()
        assert defn["type"] == "function"

    def test_name_in_definition(self, dummy_resource):
        defn = dummy_resource.get_tool_definition()
        assert defn["function"]["name"] == "dummy-resource"

    def test_description_in_definition(self, dummy_resource):
        defn = dummy_resource.get_tool_definition()
        assert "description" in defn["function"]
