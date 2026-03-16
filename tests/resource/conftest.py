"""Shared fixtures for Resource tests.

DummyResource:
  - text column input → text+"_processed" output
  - _load_model: returns a call counter

DummyAPIResource:
  - text column input → text+"_api" output
  - unload() is a no-op (BaseAPIResource behavior)
"""
from __future__ import annotations

from typing import Any, List, Type

import pytest
from pydantic import Field

from cadenza.resource.base_resource import BaseAPIResource, BaseResource, DictCompatibleModel


# ---------------------------------------------------------------------------
# Shared input/output schemas
# ---------------------------------------------------------------------------


class DummyInput(DictCompatibleModel):
    text: str = Field(..., description="Input text.")


class DummyOutput(DictCompatibleModel):
    result: str = Field(..., description="Processed text.")


# ---------------------------------------------------------------------------
# DummyResource (local model simulation)
# ---------------------------------------------------------------------------


class DummyResource(BaseResource[DummyInput, DummyOutput]):
    """Test local resource that returns text+"_processed"."""

    def __init__(self, suffix: str = "_processed") -> None:
        super().__init__(name="dummy-resource")
        self.suffix = suffix
        self.load_count: int = 0

    @property
    def input_schema(self) -> Type[DummyInput]:
        return DummyInput

    @property
    def output_schema(self) -> Type[DummyOutput]:
        return DummyOutput

    @property
    def base_description(self) -> str:
        return "A dummy local resource for testing."

    def _load_model(self) -> Any:
        self.load_count += 1
        return {"loaded": True}  # dummy model object

    def _predict_batch_impl(self, inputs: List[DummyInput]) -> List[DummyOutput]:
        return [DummyOutput(result=inp.text + self.suffix) for inp in inputs]


# ---------------------------------------------------------------------------
# DummyAPIResource (API resource simulation)
# ---------------------------------------------------------------------------


class DummyAPIResource(BaseAPIResource[DummyInput, DummyOutput]):
    """Test API resource that returns text+"_api"."""

    def __init__(self) -> None:
        super().__init__(name="dummy-api-resource")
        self._model = "api-ready"
        self._is_initialized = True

    @property
    def input_schema(self) -> Type[DummyInput]:
        return DummyInput

    @property
    def output_schema(self) -> Type[DummyOutput]:
        return DummyOutput

    @property
    def base_description(self) -> str:
        return "A dummy API resource for testing."

    def _load_model(self) -> Any:
        return "api-ready"

    def _predict_batch_impl(self, inputs: List[DummyInput]) -> List[DummyOutput]:
        return [DummyOutput(result=inp.text + "_api") for inp in inputs]


# ---------------------------------------------------------------------------
# Pytest fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def dummy_resource() -> DummyResource:
    return DummyResource()


@pytest.fixture
def dummy_api_resource() -> DummyAPIResource:
    return DummyAPIResource()
