"""GpuCacheManager tests — Size-Aware LRU + Pin/Unpin with reference counting.

Mock infrastructure: FakeGpuMemory replaces torch.cuda for deterministic,
GPU-free testing. All tests run without real GPUs.
"""
from __future__ import annotations

import concurrent.futures
import logging
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock

import pandas as pd
import pytest

from cadenza.resource.gpu_cache import GpuCacheManager, _CacheEntry
from tests.resource.conftest import DummyResource


# ---------------------------------------------------------------------------
# FakeGpuMemory — Multi-GPU torch.cuda simulator
# ---------------------------------------------------------------------------


class FakeGpuMemory:
    """Replaces torch.cuda for testing. Tracks per-device memory independently."""

    def __init__(self, total_bytes: int = 8 * 1024**3, num_devices: int = 2):
        self.total = total_bytes
        self._num_devices = num_devices
        self.allocated: Dict[int, int] = defaultdict(int)
        self._empty_cache_called = False

    def mem_get_info(self, device: int = 0) -> Tuple[int, int]:
        free = self.total - self.allocated[device]
        return (free, self.total)

    def memory_allocated(self, device: int = 0) -> int:
        return self.allocated[device]

    def empty_cache(self) -> None:
        self._empty_cache_called = True

    def is_available(self) -> bool:
        return True

    def device_count(self) -> int:
        return self._num_devices

    def simulate_load(self, device: int, size_bytes: int) -> None:
        self.allocated[device] += size_bytes

    def simulate_unload(self, device: int, size_bytes: int) -> None:
        self.allocated[device] = max(0, self.allocated[device] - size_bytes)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

GB = 1024**3


@pytest.fixture
def fake_gpu():
    return FakeGpuMemory(total_bytes=8 * GB, num_devices=2)


@pytest.fixture
def cache_mgr(fake_gpu) -> GpuCacheManager:
    """GpuCacheManager with torch.cuda replaced by FakeGpuMemory."""
    mgr = GpuCacheManager.__new__(GpuCacheManager)
    import threading
    mgr._memory_fraction = 0.9
    mgr._entries = {}
    mgr._device_budgets = {
        i: int(fake_gpu.total * 0.9) for i in range(fake_gpu._num_devices)
    }
    mgr._lock = threading.Lock()
    mgr._disabled = False
    mgr._torch_cuda = fake_gpu
    return mgr


@pytest.fixture
def disabled_cache_mgr() -> GpuCacheManager:
    """GpuCacheManager in disabled mode (no torch)."""
    mgr = GpuCacheManager.__new__(GpuCacheManager)
    import threading
    mgr._memory_fraction = 0.9
    mgr._entries = {}
    mgr._device_budgets = {}
    mgr._lock = threading.Lock()
    mgr._disabled = True
    mgr._torch_cuda = None
    return mgr


# ---------------------------------------------------------------------------
# A1. register_loaded / notify_unloaded
# ---------------------------------------------------------------------------


class TestRegisterAndUnload:

    def test_register_loaded_adds_entry(self, cache_mgr: GpuCacheManager):
        cache_mgr.register_loaded("model_a", device=0, memory_bytes=500_000_000)
        usage = cache_mgr.get_usage(device=0)
        assert "model_a" in usage["loaded_models"]
        assert usage["used"] == 500_000_000

    def test_register_multiple_models(self, cache_mgr: GpuCacheManager):
        cache_mgr.register_loaded("model_a", device=0, memory_bytes=500_000_000)
        cache_mgr.register_loaded("model_b", device=0, memory_bytes=300_000_000)
        usage = cache_mgr.get_usage(device=0)
        assert usage["used"] == 800_000_000
        assert len(usage["loaded_models"]) == 2

    def test_notify_unloaded_removes_entry(self, cache_mgr: GpuCacheManager):
        cache_mgr.register_loaded("model_a", device=0, memory_bytes=500_000_000)
        cache_mgr.notify_unloaded("model_a")
        usage = cache_mgr.get_usage(device=0)
        assert "model_a" not in usage["loaded_models"]
        assert usage["used"] == 0

    def test_notify_unloaded_nonexistent_is_noop(self, cache_mgr: GpuCacheManager):
        cache_mgr.notify_unloaded("nonexistent")  # no error


# ---------------------------------------------------------------------------
# A2. notify_access — LRU order
# ---------------------------------------------------------------------------


class TestNotifyAccess:

    def test_access_updates_lru_order(self, cache_mgr: GpuCacheManager):
        cache_mgr.register_loaded("old", device=0, memory_bytes=100_000_000)
        time.sleep(0.01)  # ensure monotonic separation
        cache_mgr.register_loaded("new", device=0, memory_bytes=100_000_000)
        cache_mgr.notify_access("old")  # old is now most-recent
        # Verify internal state: old.last_access > new.last_access
        assert cache_mgr._entries["old"].last_access > cache_mgr._entries["new"].last_access

    def test_access_nonexistent_is_noop(self, cache_mgr: GpuCacheManager):
        cache_mgr.notify_access("nonexistent")  # no error


# ---------------------------------------------------------------------------
# A3. ensure_memory — core eviction logic
# ---------------------------------------------------------------------------


class TestEnsureMemory:

    def test_sufficient_memory_returns_empty(self, cache_mgr: GpuCacheManager, fake_gpu: FakeGpuMemory):
        fake_gpu.allocated[0] = 1 * GB  # 1GB used, 7GB free
        result = cache_mgr.ensure_memory(device=0, required_bytes=1 * GB)
        assert result == []

    def test_evicts_lru_order(self, cache_mgr: GpuCacheManager, fake_gpu: FakeGpuMemory):
        cache_mgr.register_loaded("oldest", device=0, memory_bytes=2 * GB)
        time.sleep(0.01)
        cache_mgr.register_loaded("middle", device=0, memory_bytes=2 * GB)
        time.sleep(0.01)
        cache_mgr.register_loaded("newest", device=0, memory_bytes=2 * GB)
        fake_gpu.allocated[0] = 6 * GB  # 2GB free

        # Need 3GB → 2GB free + oldest(2GB) = 4GB → evict oldest only
        result = cache_mgr.ensure_memory(device=0, required_bytes=3 * GB)
        assert result == ["oldest"]

    def test_evicts_multiple_models_if_needed(self, cache_mgr: GpuCacheManager, fake_gpu: FakeGpuMemory):
        cache_mgr.register_loaded("a", device=0, memory_bytes=1 * GB)
        time.sleep(0.01)
        cache_mgr.register_loaded("b", device=0, memory_bytes=1 * GB)
        time.sleep(0.01)
        cache_mgr.register_loaded("c", device=0, memory_bytes=1 * GB)
        fake_gpu.allocated[0] = 7 * GB  # 1GB free

        # Need 4GB → 1GB free + a(1G) + b(1G) + c(1G) = 4GB
        result = cache_mgr.ensure_memory(device=0, required_bytes=4 * GB)
        assert result == ["a", "b", "c"]

    def test_skips_pinned_models(self, cache_mgr: GpuCacheManager, fake_gpu: FakeGpuMemory):
        cache_mgr.register_loaded("pinned_model", device=0, memory_bytes=2 * GB)
        time.sleep(0.01)
        cache_mgr.register_loaded("free_model", device=0, memory_bytes=2 * GB)
        cache_mgr.pin("pinned_model")
        fake_gpu.allocated[0] = 6 * GB

        result = cache_mgr.ensure_memory(device=0, required_bytes=3 * GB)
        assert "pinned_model" not in result
        assert "free_model" in result

    def test_raises_memory_error_when_impossible(self, cache_mgr: GpuCacheManager, fake_gpu: FakeGpuMemory):
        cache_mgr.register_loaded("pinned", device=0, memory_bytes=6 * GB)
        cache_mgr.pin("pinned")
        fake_gpu.allocated[0] = 7 * GB

        with pytest.raises(MemoryError):
            cache_mgr.ensure_memory(device=0, required_bytes=4 * GB)

    def test_empty_cache_called_before_measurement(self, cache_mgr: GpuCacheManager, fake_gpu: FakeGpuMemory):
        fake_gpu.allocated[0] = 7 * GB
        cache_mgr.register_loaded("m", device=0, memory_bytes=1 * GB)
        try:
            cache_mgr.ensure_memory(device=0, required_bytes=500_000_000)
        except MemoryError:
            pass
        assert fake_gpu._empty_cache_called is True

    def test_lru_order_respects_access_time(self, cache_mgr: GpuCacheManager, fake_gpu: FakeGpuMemory):
        cache_mgr.register_loaded("a", device=0, memory_bytes=2 * GB)
        time.sleep(0.01)
        cache_mgr.register_loaded("b", device=0, memory_bytes=2 * GB)
        cache_mgr.notify_access("a")  # a becomes most-recent
        fake_gpu.allocated[0] = 6 * GB

        # b is older → evict b first
        result = cache_mgr.ensure_memory(device=0, required_bytes=3 * GB)
        assert result == ["b"]

    def test_only_evicts_from_target_device(self, cache_mgr: GpuCacheManager, fake_gpu: FakeGpuMemory):
        cache_mgr.register_loaded("gpu0_model", device=0, memory_bytes=2 * GB)
        cache_mgr.register_loaded("gpu1_model", device=1, memory_bytes=2 * GB)
        fake_gpu.allocated[0] = 7 * GB

        result = cache_mgr.ensure_memory(device=0, required_bytes=3 * GB)
        assert "gpu1_model" not in result

    def test_cpu_device_skipped(self, cache_mgr: GpuCacheManager):
        result = cache_mgr.ensure_memory(device=-1, required_bytes=999_999_999)
        assert result == []

    def test_error_message_contains_debug_info(self, cache_mgr: GpuCacheManager, fake_gpu: FakeGpuMemory):
        cache_mgr.register_loaded("big_pinned", device=0, memory_bytes=4 * GB)
        cache_mgr.pin("big_pinned")
        fake_gpu.allocated[0] = 7 * GB

        with pytest.raises(MemoryError, match="big_pinned"):
            cache_mgr.ensure_memory(device=0, required_bytes=4 * GB)

    def test_required_exceeds_total_budget(self, cache_mgr: GpuCacheManager):
        budget = int(8 * GB * 0.9)  # 7.2GB
        with pytest.raises(MemoryError):
            cache_mgr.ensure_memory(device=0, required_bytes=budget + 1)


# ---------------------------------------------------------------------------
# A4. pin / unpin — Reference Counting
# ---------------------------------------------------------------------------


class TestPinUnpin:

    def test_pin_prevents_eviction(self, cache_mgr: GpuCacheManager, fake_gpu: FakeGpuMemory):
        cache_mgr.register_loaded("m", device=0, memory_bytes=2 * GB)
        cache_mgr.pin("m")
        fake_gpu.allocated[0] = 7 * GB

        with pytest.raises(MemoryError):
            cache_mgr.ensure_memory(device=0, required_bytes=4 * GB)

    def test_unpin_allows_eviction(self, cache_mgr: GpuCacheManager, fake_gpu: FakeGpuMemory):
        cache_mgr.register_loaded("m", device=0, memory_bytes=2 * GB)
        cache_mgr.pin("m")
        cache_mgr.unpin("m")
        fake_gpu.allocated[0] = 7 * GB

        result = cache_mgr.ensure_memory(device=0, required_bytes=3 * GB)
        assert "m" in result

    def test_reference_counting_double_pin(self, cache_mgr: GpuCacheManager, fake_gpu: FakeGpuMemory):
        cache_mgr.register_loaded("m", device=0, memory_bytes=2 * GB)
        cache_mgr.pin("m")
        cache_mgr.pin("m")
        cache_mgr.unpin("m")  # count: 2 → 1
        fake_gpu.allocated[0] = 7 * GB

        with pytest.raises(MemoryError):
            cache_mgr.ensure_memory(device=0, required_bytes=4 * GB)

    def test_reference_counting_full_unpin(self, cache_mgr: GpuCacheManager, fake_gpu: FakeGpuMemory):
        cache_mgr.register_loaded("m", device=0, memory_bytes=2 * GB)
        cache_mgr.pin("m")
        cache_mgr.pin("m")
        cache_mgr.unpin("m")
        cache_mgr.unpin("m")  # count: 0
        fake_gpu.allocated[0] = 7 * GB

        result = cache_mgr.ensure_memory(device=0, required_bytes=3 * GB)
        assert "m" in result

    def test_unpin_below_zero_clamps(self, cache_mgr: GpuCacheManager):
        cache_mgr.register_loaded("m", device=0, memory_bytes=100)
        cache_mgr.unpin("m")  # no error, stays 0
        cache_mgr.unpin("m")  # still no error
        assert cache_mgr._entries["m"].pin_count == 0

    def test_pin_nonexistent_is_noop(self, cache_mgr: GpuCacheManager):
        cache_mgr.pin("nonexistent")
        cache_mgr.unpin("nonexistent")


# ---------------------------------------------------------------------------
# A5. validate_plan_fits
# ---------------------------------------------------------------------------


class TestValidatePlanFits:

    def test_no_warning_when_fits(self, cache_mgr: GpuCacheManager, caplog):
        cache_mgr.register_loaded("a", device=0, memory_bytes=1 * GB)
        cache_mgr.register_loaded("b", device=0, memory_bytes=1 * GB)
        with caplog.at_level(logging.WARNING):
            cache_mgr.validate_plan_fits({"a", "b"}, device=0)
        assert "OOM" not in caplog.text

    def test_warning_when_exceeds_budget(self, cache_mgr: GpuCacheManager, caplog):
        cache_mgr.register_loaded("huge_a", device=0, memory_bytes=4 * GB)
        cache_mgr.register_loaded("huge_b", device=0, memory_bytes=4 * GB)
        with caplog.at_level(logging.WARNING):
            cache_mgr.validate_plan_fits({"huge_a", "huge_b"}, device=0)
        assert "OOM" in caplog.text

    def test_uses_default_estimate_for_unloaded(self, cache_mgr: GpuCacheManager, caplog):
        # 8 unknown models × 1GB default = 8GB > 7.2GB budget
        specs = {f"unknown_{i}" for i in range(8)}
        with caplog.at_level(logging.WARNING):
            cache_mgr.validate_plan_fits(specs, device=0)
        assert "OOM" in caplog.text


# ---------------------------------------------------------------------------
# A6. get_usage
# ---------------------------------------------------------------------------


class TestGetUsage:

    def test_empty_device_usage(self, cache_mgr: GpuCacheManager):
        usage = cache_mgr.get_usage(device=0)
        assert usage["used"] == 0
        assert usage["loaded_models"] == []
        assert usage["budget"] > 0

    def test_usage_reflects_loaded_models(self, cache_mgr: GpuCacheManager):
        cache_mgr.register_loaded("a", device=0, memory_bytes=1_000)
        cache_mgr.register_loaded("b", device=0, memory_bytes=2_000)
        usage = cache_mgr.get_usage(device=0)
        assert usage["used"] == 3_000
        assert set(usage["loaded_models"]) == {"a", "b"}

    def test_usage_per_device_isolation(self, cache_mgr: GpuCacheManager):
        cache_mgr.register_loaded("gpu0", device=0, memory_bytes=1_000)
        cache_mgr.register_loaded("gpu1", device=1, memory_bytes=2_000)
        usage0 = cache_mgr.get_usage(device=0)
        usage1 = cache_mgr.get_usage(device=1)
        assert usage0["used"] == 1_000
        assert usage1["used"] == 2_000
        assert "gpu0" in usage0["loaded_models"]
        assert "gpu1" in usage1["loaded_models"]


# ---------------------------------------------------------------------------
# A7. disabled mode (no torch)
# ---------------------------------------------------------------------------


class TestDisabledMode:

    def test_ensure_memory_returns_empty_when_disabled(self, disabled_cache_mgr: GpuCacheManager):
        result = disabled_cache_mgr.ensure_memory(device=0, required_bytes=999 * GB)
        assert result == []

    def test_register_is_noop_when_disabled(self, disabled_cache_mgr: GpuCacheManager):
        disabled_cache_mgr.register_loaded("m", device=0, memory_bytes=1_000)
        assert "m" not in disabled_cache_mgr._entries

    def test_pin_unpin_noop_when_disabled(self, disabled_cache_mgr: GpuCacheManager):
        disabled_cache_mgr.pin("m")
        disabled_cache_mgr.unpin("m")
        # no error

    def test_notify_access_noop_when_disabled(self, disabled_cache_mgr: GpuCacheManager):
        disabled_cache_mgr.notify_access("m")
        # no error

    def test_notify_unloaded_noop_when_disabled(self, disabled_cache_mgr: GpuCacheManager):
        disabled_cache_mgr.notify_unloaded("m")
        # no error


# ---------------------------------------------------------------------------
# A8. Thread Safety — Concurrency
# ---------------------------------------------------------------------------


class TestConcurrency:

    def test_concurrent_pin_unpin_reference_counting(self, cache_mgr: GpuCacheManager):
        cache_mgr.register_loaded("shared_model", device=0, memory_bytes=100)

        def pin_and_unpin():
            cache_mgr.pin("shared_model")
            cache_mgr.unpin("shared_model")

        with concurrent.futures.ThreadPoolExecutor(max_workers=20) as executor:
            futures = [executor.submit(pin_and_unpin) for _ in range(100)]
            concurrent.futures.wait(futures)

        assert cache_mgr._entries["shared_model"].pin_count == 0

    def test_concurrent_register_and_ensure_memory(self, cache_mgr: GpuCacheManager, fake_gpu: FakeGpuMemory):
        fake_gpu.allocated[0] = 6 * GB
        errors: List[Exception] = []

        def register_models(start_id: int):
            try:
                for i in range(10):
                    name = f"model_{start_id}_{i}"
                    cache_mgr.register_loaded(name, device=0, memory_bytes=10_000)
            except Exception as e:
                errors.append(e)

        def ensure_repeatedly():
            try:
                for _ in range(10):
                    cache_mgr.ensure_memory(device=0, required_bytes=100_000)
            except MemoryError:
                pass  # expected
            except Exception as e:
                errors.append(e)

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            futures = [
                executor.submit(register_models, 0),
                executor.submit(register_models, 1),
                executor.submit(ensure_repeatedly),
                executor.submit(ensure_repeatedly),
            ]
            concurrent.futures.wait(futures)

        assert errors == [], f"Unexpected errors: {errors}"

    def test_concurrent_notify_access(self, cache_mgr: GpuCacheManager):
        for i in range(10):
            cache_mgr.register_loaded(f"m_{i}", device=0, memory_bytes=100)

        errors: List[Exception] = []

        def access_models():
            try:
                for i in range(10):
                    cache_mgr.notify_access(f"m_{i}")
            except Exception as e:
                errors.append(e)

        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            futures = [executor.submit(access_models) for _ in range(20)]
            concurrent.futures.wait(futures)

        assert errors == []
