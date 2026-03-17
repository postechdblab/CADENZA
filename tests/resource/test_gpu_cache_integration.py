"""Integration tests: BaseResource + GpuCacheManager + ResourceManager."""
from __future__ import annotations

from typing import Any, List, Type
from unittest.mock import MagicMock

import pandas as pd
import pytest
from pydantic import Field

from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.gpu_cache import DEFAULT_ESTIMATED_GPU_BYTES, GpuCacheManager


# ---------------------------------------------------------------------------
# Test schemas & resources
# ---------------------------------------------------------------------------


class _In(DictCompatibleModel):
    text: str = Field(..., description="input")


class _Out(DictCompatibleModel):
    result: str = Field(..., description="output")


class GpuDummyResource(BaseResource[_In, _Out]):
    """Dummy resource that pretends to load on GPU."""

    estimated_gpu_bytes: int = 500_000_000  # 500MB

    def __init__(self, name: str = "gpu-dummy") -> None:
        super().__init__(name=name)

    @property
    def input_schema(self) -> Type[_In]:
        return _In

    @property
    def output_schema(self) -> Type[_Out]:
        return _Out

    @property
    def base_description(self) -> str:
        return "GPU dummy resource."

    def _load_model(self) -> Any:
        return {"loaded": True}

    def _predict_batch_impl(self, inputs: List[_In]) -> List[_Out]:
        return [_Out(result=inp.text + "_done") for inp in inputs]


# ---------------------------------------------------------------------------
# Mock ResourceManager (lightweight, no auto-discovery)
# ---------------------------------------------------------------------------


class MockRM:
    """Minimal mock of ResourceManager with _gpu_cache and unload tracking."""

    def __init__(self, cache: GpuCacheManager) -> None:
        self._gpu_cache = cache
        self.unloaded: List[str] = []
        self._resources: dict = {}

    def get_batch_size(self) -> int:
        return 32

    def register(self, resource: BaseResource, name: str) -> None:
        resource.rm = self
        self._resources[name] = resource

    def get(self, name: str) -> BaseResource:
        return self._resources[name]

    def unload(self, name: str) -> None:
        self.unloaded.append(name)
        res = self._resources.get(name)
        if res is not None:
            res.unload()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def disabled_cache() -> GpuCacheManager:
    """Cache manager in disabled mode (no torch)."""
    mgr = object.__new__(GpuCacheManager)
    mgr._memory_fraction = 0.9
    mgr._entries = {}
    mgr._device_budgets = {}
    mgr._lock = __import__("threading").Lock()
    mgr._disabled = True
    mgr._torch_cuda = None
    return mgr


@pytest.fixture
def mock_rm(disabled_cache: GpuCacheManager) -> MockRM:
    """MockRM with a disabled cache (no actual GPU)."""
    return MockRM(disabled_cache)


# ---------------------------------------------------------------------------
# B1. BaseResource + GpuCacheManager integration
# ---------------------------------------------------------------------------


class TestBaseResourceCacheIntegration:

    def test_initialize_with_cache_disabled_still_works(self, mock_rm):
        """Cache disabled mode doesn't interfere with normal initialize."""
        res = GpuDummyResource("test-res")
        res.device = 0
        mock_rm.register(res, "test-res")
        res.initialize()
        assert res._is_initialized

    def test_initialize_cpu_skips_cache(self, mock_rm):
        """CPU resource (device=-1) skips cache manager entirely."""
        res = GpuDummyResource("cpu-res")
        res.device = -1
        mock_rm.register(res, "cpu-res")
        res.initialize()
        assert res._is_initialized

    def test_initialize_no_rm_works(self):
        """Resource with no resource manager initializes normally."""
        res = GpuDummyResource("no-rm")
        res.device = 0
        res.initialize()
        assert res._is_initialized

    def test_unload_calls_notify_unloaded(self, mock_rm):
        """unload() calls cache_mgr.notify_unloaded."""
        cache = mock_rm._gpu_cache
        cache.notify_unloaded = MagicMock()

        res = GpuDummyResource("unload-test")
        res.device = 0
        mock_rm.register(res, "unload-test")
        res.initialize()
        res.unload()

        cache.notify_unloaded.assert_called_once_with("unload-test")

    def test_unload_resets_gpu_memory_bytes(self, mock_rm):
        """unload() resets _gpu_memory_bytes to 0."""
        res = GpuDummyResource("mem-reset")
        res.device = 0
        mock_rm.register(res, "mem-reset")
        res.initialize()
        res._gpu_memory_bytes = 12345  # simulate measured
        res.unload()
        assert res._gpu_memory_bytes == 0

    def test_predict_batch_calls_notify_access(self, mock_rm):
        """predict_batch calls cache_mgr.notify_access."""
        cache = mock_rm._gpu_cache
        cache.notify_access = MagicMock()

        res = GpuDummyResource("access-test")
        res.device = 0
        mock_rm.register(res, "access-test")
        res.initialize()

        res.predict_batch(pd.DataFrame({"text": ["hello"]}))
        cache.notify_access.assert_called_with("access-test")

    def test_predict_batch_no_rm_no_error(self):
        """predict_batch with no rm doesn't crash."""
        res = GpuDummyResource("no-rm-pred")
        result = res.predict_batch(pd.DataFrame({"text": ["x"]}))
        assert list(result["result"]) == ["x_done"]

    def test_estimated_gpu_bytes_default(self):
        """BaseResource has default estimated_gpu_bytes."""
        res = GpuDummyResource()
        assert res.estimated_gpu_bytes == 500_000_000

    def test_estimated_gpu_bytes_class_default(self):
        """BaseResource base class default is DEFAULT_ESTIMATED_GPU_BYTES (1GB)."""
        assert BaseResource.estimated_gpu_bytes == DEFAULT_ESTIMATED_GPU_BYTES


# ---------------------------------------------------------------------------
# B2. Eviction flow integration (with a fake cache that returns evict targets)
# ---------------------------------------------------------------------------


class TestEvictionFlow:

    def test_initialize_evicts_targets(self):
        """When ensure_memory returns targets, rm.unload() is called for each."""
        cache = MagicMock(spec=GpuCacheManager)
        cache._disabled = False
        cache.ensure_memory.return_value = ["old_model_a", "old_model_b"]

        rm = MockRM(cache)

        res = GpuDummyResource("new-model")
        res.device = 0
        rm.register(res, "new-model")
        res.initialize()

        # ensure_memory was called with estimated bytes
        cache.ensure_memory.assert_called_once_with(0, 500_000_000)
        # eviction targets were unloaded
        assert "old_model_a" in rm.unloaded
        assert "old_model_b" in rm.unloaded
        # register_loaded was called after load
        cache.register_loaded.assert_called_once()

    def test_initialize_no_eviction_needed(self):
        """When ensure_memory returns [], no unloads happen."""
        cache = MagicMock(spec=GpuCacheManager)
        cache._disabled = False
        cache.ensure_memory.return_value = []

        rm = MockRM(cache)
        res = GpuDummyResource("model")
        res.device = 0
        rm.register(res, "model")
        res.initialize()

        assert rm.unloaded == []
        cache.register_loaded.assert_called_once()
