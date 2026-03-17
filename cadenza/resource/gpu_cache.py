"""GpuCacheManager — Size-Aware LRU GPU memory cache.

Tracks loaded models per GPU device, evicts least-recently-used models
when memory is insufficient, and supports reference-counted pinning to
protect models during cascade execution.

Thread-safe: all public methods are protected by a single lock.
Gracefully degrades to no-op when torch is not installed.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)

# Default estimated GPU memory for models that haven't been loaded yet.
DEFAULT_ESTIMATED_GPU_BYTES = 1 * 1024 * 1024 * 1024  # 1GB


@dataclass
class _CacheEntry:
    resource_name: str
    device: int
    memory_bytes: int
    last_access: float  # time.monotonic()
    pin_count: int = 0


class GpuCacheManager:
    """Size-Aware LRU cache manager for GPU-loaded ML models.

    Args:
        memory_fraction: Fraction of total GPU memory to use as budget (default 0.9).
                         The remaining 10% is reserved for PyTorch internal
                         fragmentation and runtime overhead.
    """

    def __init__(self, memory_fraction: float = 0.9) -> None:
        self._memory_fraction = memory_fraction
        self._entries: Dict[str, _CacheEntry] = {}
        self._device_budgets: Dict[int, int] = {}
        self._lock = threading.Lock()
        self._disabled = False

        # Attempt to import torch and cache device info
        try:
            import torch  # type: ignore[import-untyped]
            self._torch_cuda = torch.cuda
            if torch.cuda.is_available():
                num_gpus = torch.cuda.device_count()
                for i in range(num_gpus):
                    _, total = torch.cuda.mem_get_info(i)
                    self._device_budgets[i] = int(total * memory_fraction)
                logger.info(
                    "GpuCacheManager: %d GPU(s), budgets=%s",
                    num_gpus,
                    {k: f"{v / 1e9:.1f}GB" for k, v in self._device_budgets.items()},
                )
            else:
                logger.info("GpuCacheManager: no CUDA GPUs, running in disabled mode.")
                self._disabled = True
        except ImportError:
            logger.info("GpuCacheManager: torch not installed, running in disabled mode.")
            self._torch_cuda = None
            self._disabled = True

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def ensure_memory(self, device: int, required_bytes: int) -> List[str]:
        """Ensure enough free memory on device for required_bytes.

        Does NOT unload models itself — returns the names of models that
        should be evicted. The caller is responsible for calling
        ``ResourceManager.unload()`` on each.

        Args:
            device: GPU device ID. Returns [] immediately for device < 0 (CPU).
            required_bytes: Bytes needed for the new model.

        Returns:
            List of resource names to evict, in LRU order.

        Raises:
            MemoryError: If required memory cannot be freed even after
                         evicting all unpinned models on the device.
        """
        if self._disabled or device < 0:
            return []

        with self._lock:
            return self._ensure_memory_locked(device, required_bytes)

    def register_loaded(self, resource_name: str, device: int, memory_bytes: int) -> None:
        """Register a newly loaded model in the cache tracker."""
        if self._disabled or device < 0:
            return

        with self._lock:
            existing = self._entries.get(resource_name)
            pin_count = existing.pin_count if existing is not None else 0
            self._entries[resource_name] = _CacheEntry(
                resource_name=resource_name,
                device=device,
                memory_bytes=memory_bytes,
                last_access=time.monotonic(),
                pin_count=pin_count,
            )
            logger.debug(
                "GpuCacheManager: registered '%s' on GPU %d (%d bytes)",
                resource_name, device, memory_bytes,
            )

    def notify_access(self, resource_name: str) -> None:
        """Update LRU timestamp for a resource (called on predict_batch)."""
        if self._disabled:
            return

        with self._lock:
            entry = self._entries.get(resource_name)
            if entry is not None:
                entry.last_access = time.monotonic()

    def notify_unloaded(self, resource_name: str) -> None:
        """Remove a resource from the cache tracker (called on unload)."""
        if self._disabled:
            return

        with self._lock:
            self._entries.pop(resource_name, None)

    def pin(self, resource_name: str) -> None:
        """Increment pin reference count. Pinned models are not evictable."""
        if self._disabled:
            return

        with self._lock:
            entry = self._entries.get(resource_name)
            if entry is not None:
                entry.pin_count += 1

    def unpin(self, resource_name: str) -> None:
        """Decrement pin reference count. Model becomes evictable at count 0."""
        if self._disabled:
            return

        with self._lock:
            entry = self._entries.get(resource_name)
            if entry is not None:
                entry.pin_count = max(0, entry.pin_count - 1)

    def validate_plan_fits(self, specs: Set[str], device: int) -> None:
        """Log a warning if the total estimated memory for specs exceeds the device budget."""
        if self._disabled or device < 0:
            return

        with self._lock:
            budget = self._device_budgets.get(device, 0)
            if budget <= 0:
                return

            total = 0
            for s in specs:
                entry = self._entries.get(s)
                if entry is not None:
                    total += entry.memory_bytes
                else:
                    total += DEFAULT_ESTIMATED_GPU_BYTES

            if total > budget:
                logger.warning(
                    "Plan requires ~%.1fGB but GPU %d budget is %.1fGB. OOM may occur during execution.",
                    total / 1e9, device, budget / 1e9,
                )

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def get_usage(self, device: int) -> Dict[str, Any]:
        """Return memory usage summary for a device.

        Returns:
            Dict with keys: total, budget, used, free, loaded_models.
        """
        with self._lock:
            budget = self._device_budgets.get(device, 0)
            total = 0
            if self._torch_cuda is not None and not self._disabled:
                try:
                    _, total = self._torch_cuda.mem_get_info(device)
                except Exception:
                    total = budget

            used = sum(
                e.memory_bytes for e in self._entries.values()
                if e.device == device
            )
            loaded = [
                e.resource_name for e in self._entries.values()
                if e.device == device
            ]

            return {
                "total": total,
                "budget": budget,
                "used": used,
                "free": max(budget - used, 0),
                "loaded_models": loaded,
            }

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _ensure_memory_locked(self, device: int, required_bytes: int) -> List[str]:
        """Core eviction logic. Must be called while holding self._lock."""
        budget = self._device_budgets.get(device, 0)

        # Fast path: required exceeds total budget — impossible even with empty GPU
        if budget > 0 and required_bytes > budget:
            pinned_info = self._pinned_debug_info(device)
            raise MemoryError(
                f"GPU {device}: requested {required_bytes / 1e9:.1f}GB exceeds "
                f"total budget {budget / 1e9:.1f}GB. {pinned_info}"
            )

        # Flush PyTorch caching allocator before measuring
        if self._torch_cuda is not None:
            self._torch_cuda.empty_cache()

        free = self._get_free_bytes(device)

        if free >= required_bytes:
            return []

        # Collect unpinned entries on this device, sorted by last_access (oldest first)
        candidates = sorted(
            (e for e in self._entries.values() if e.device == device and e.pin_count == 0),
            key=lambda e: e.last_access,
        )

        evict_list: List[str] = []
        freed = free

        for entry in candidates:
            evict_list.append(entry.resource_name)
            freed += entry.memory_bytes
            if freed >= required_bytes:
                return evict_list

        # Could not free enough
        pinned_info = self._pinned_debug_info(device)
        raise MemoryError(
            f"GPU {device}: need {required_bytes / 1e9:.2f}GB, "
            f"max freeable {freed / 1e9:.2f}GB. {pinned_info}"
        )

    def _get_free_bytes(self, device: int) -> int:
        """Get current free bytes on device from torch.cuda."""
        if self._torch_cuda is None:
            return 0
        try:
            free, _ = self._torch_cuda.mem_get_info(device)
            return free
        except Exception:
            return 0

    def _pinned_debug_info(self, device: int) -> str:
        """Build debug string describing pinned models on the device."""
        pinned = [
            f"{e.resource_name}({e.memory_bytes / 1e9:.1f}GB)"
            for e in self._entries.values()
            if e.device == device and e.pin_count > 0
        ]
        if pinned:
            return f"[pinned: {', '.join(pinned)}]"
        return "[no pinned models]"
