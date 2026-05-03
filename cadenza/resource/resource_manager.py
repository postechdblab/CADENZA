"""ResourceManager: Central registry for all ML tools.

Features:
- Instance-based (no global singleton)
- Automatically bridges Adapters to Resources via ClientRegistry
- Auto-discovery and registration from the tools/ directory
- GPU round-robin allocation
- Batch size configuration
- Cost tracking (CostTracker context manager)
"""
from __future__ import annotations

import importlib.util
import inspect
import logging
import os
import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from cadenza.resource.base_resource import BaseAPIResource, BaseResource
from cadenza.resource.gpu_cache import GpuCacheManager
from cadenza.resource.tasks import (
    TaskSpec,
    TextEmbedding,
    TextGeneration,
    VisionLanguage,
)

# Mapping from legacy ResourceRole strings to their TaskSpec equivalent key.
# Used by assign_role() to keep both namespaces in sync.
_LEGACY_ROLE_TO_TS_KEY: Dict[str, str] = {}  # populated after ResourceRole is defined

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# GPU Allocator
# ---------------------------------------------------------------------------


class GpuRoundRobinAllocator:
    """Allocates usable GPUs in a round-robin fashion.

    A GPU is "usable" iff (a) it appears in the optional ``CADENZA_GPUS``
    allowlist (comma-separated device ids; default = all visible devices)
    and (b) its currently-free memory is at least
    ``CADENZA_MIN_GPU_FREE_GB`` (default 8.0 GB). This lets cadenza share a
    node where other users or processes have already claimed some GPUs.
    """

    _DEFAULT_MIN_FREE_GB = 8.0

    def __init__(self) -> None:
        self.devices: List[int] = []
        self.next_idx: int = 0

        allowlist = self._parse_allowlist(os.environ.get("CADENZA_GPUS"))
        try:
            min_free_gb = float(
                os.environ.get("CADENZA_MIN_GPU_FREE_GB", self._DEFAULT_MIN_FREE_GB)
            )
        except ValueError:
            logger.warning(
                "Invalid CADENZA_MIN_GPU_FREE_GB=%r, using default %.1f",
                os.environ.get("CADENZA_MIN_GPU_FREE_GB"),
                self._DEFAULT_MIN_FREE_GB,
            )
            min_free_gb = self._DEFAULT_MIN_FREE_GB

        try:
            import torch  # type: ignore[import-untyped]
            if not torch.cuda.is_available():
                logger.info("No CUDA GPUs found. Using CPU.")
                return
            total = torch.cuda.device_count()
            for i in range(total):
                if allowlist is not None and i not in allowlist:
                    logger.info("GPU %d: excluded by CADENZA_GPUS, skipping.", i)
                    continue
                try:
                    free_bytes, _ = torch.cuda.mem_get_info(i)
                    free_gb = free_bytes / (1024 ** 3)
                except Exception as exc:
                    logger.warning("GPU %d: mem_get_info failed (%s); skipping.", i, exc)
                    continue
                if free_gb < min_free_gb:
                    logger.warning(
                        "GPU %d: only %.1f GB free (need %.1f); skipping.",
                        i, free_gb, min_free_gb,
                    )
                    continue
                self.devices.append(i)
                logger.info("GPU %d: %.1f GB free — usable.", i, free_gb)

            if self.devices:
                logger.info("GPU allocator will round-robin over: %s", self.devices)
            else:
                logger.warning(
                    "No GPU met %.1f GB free threshold (allowlist=%s); falling back to CPU.",
                    min_free_gb, allowlist,
                )
        except ImportError:
            logger.debug("PyTorch not installed. GPU allocation disabled.")

    @staticmethod
    def _parse_allowlist(raw: Optional[str]) -> Optional[set]:
        if not raw:
            return None
        out = set()
        for tok in raw.split(","):
            tok = tok.strip()
            if not tok:
                continue
            try:
                out.add(int(tok))
            except ValueError:
                logger.warning("CADENZA_GPUS: ignoring non-integer token %r", tok)
        return out or None

    @property
    def num_gpus(self) -> int:
        return len(self.devices)

    def get_next_device(self) -> int:
        """Returns the next usable GPU id, or -1 (CPU) if none."""
        if not self.devices:
            return -1
        dev = self.devices[self.next_idx % len(self.devices)]
        self.next_idx += 1
        return dev


# ---------------------------------------------------------------------------
# CostProfile
# ---------------------------------------------------------------------------


@dataclass
class CostProfile:
    """Cost profile returned by the track_cost() context manager.

    Attributes:
        api_cost_usd:           Total API call cost (accumulated from adapter Usage.cost)
        local_compute_cost_usd: Estimated local model GPU server cost (runtime × hourly rate)
        total_cost_usd:         Sum of api + local
        wall_clock_seconds:     Total elapsed time of the with block (seconds)
        details:                Dict of per-resource breakdown details
    """

    api_cost_usd: float
    local_compute_cost_usd: float
    total_cost_usd: float
    wall_clock_seconds: float
    details: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# CostTracker
# ---------------------------------------------------------------------------


class CostTracker:
    """ResourceManager.track_cost() context manager.

    Usage::

        # Track API cost only
        with rm.track_cost() as tracker:
            rm.get("gpt-4o").predict_batch(df)
        profile = tracker.profile()
        print(profile.api_cost_usd)

        # Track API + local GPU cost together (based on $0.71/hr NCasT4_v3)
        with rm.track_cost(include_local=True, gpu_hourly_rate=0.71) as tracker:
            rm.get("gpt-4o").predict_batch(df)
            rm.get("BertNerResource").predict_batch(df)
        profile = tracker.profile()
        print(profile.total_cost_usd)
    """

    def __init__(
        self,
        resource_manager: "ResourceManager",
        include_local: bool = False,
        gpu_hourly_rate: float = 0.71,
    ) -> None:
        self.rm = resource_manager
        self.include_local = include_local
        self.gpu_hourly_rate = gpu_hourly_rate
        self._start_snapshot: Dict[str, Dict[str, Any]] = {}
        self._start_time: float = 0.0

    def __enter__(self) -> "CostTracker":
        self._start_snapshot = self.rm.get_global_usage_snapshot()
        self._start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        pass

    def profile(self) -> CostProfile:
        """Calculates and returns the cost profile up to the current point in time."""
        current = self.rm.get_global_usage_snapshot()
        wall_clock = time.perf_counter() - self._start_time
        api_cost = 0.0
        local_cost = 0.0
        details: Dict[str, Any] = {}

        for name, start in self._start_snapshot.items():
            if name not in current:
                continue
            curr = current[name]
            delta_runtime = curr["runtime_seconds"] - start["runtime_seconds"]

            if curr["type"] == "api":
                delta_cost = curr["cost_usd"] - start.get("cost_usd", 0.0)
                delta_prompt = curr["prompt_tokens"] - start.get("prompt_tokens", 0)
                delta_completion = curr["completion_tokens"] - start.get("completion_tokens", 0)
                api_cost += delta_cost
                details[name] = {
                    "type": "api",
                    "cost_usd": round(delta_cost, 6),
                    "prompt_tokens": delta_prompt,
                    "completion_tokens": delta_completion,
                    "runtime_seconds": round(delta_runtime, 3),
                }
            elif self.include_local and delta_runtime > 0:
                compute = delta_runtime / 3600.0 * self.gpu_hourly_rate
                local_cost += compute
                details[name] = {
                    "type": "local",
                    "runtime_seconds": round(delta_runtime, 3),
                    "compute_cost_usd": round(compute, 6),
                }

        return CostProfile(
            api_cost_usd=round(api_cost, 6),
            local_compute_cost_usd=round(local_cost, 6),
            total_cost_usd=round(api_cost + local_cost, 6),
            wall_clock_seconds=round(wall_clock, 3),
            details=details,
        )


# ---------------------------------------------------------------------------
# ResourceRole — canonical capability role names for kernel code
# ---------------------------------------------------------------------------


class ResourceRole:
    """Deprecated: use TaskSpec category classes instead (TextGeneration, TextEmbedding, …).

    Kept for backward compatibility only. New code should use::

        rm.assign(TextGeneration.default, "my-gpt4o-mini")
        rm.get(TextGeneration.default)
    """

    # LLM tiers
    STRONG = "role::strong"
    DEFAULT = "role::default"
    FAST = "role::fast"

    # Modality-specialised
    VISION = "role::vision"
    AUDIO = "role::audio"

    # Embedding
    EMBED = "role::embed"


# Populate bridge map now that ResourceRole and TaskSpec imports are available.
_LEGACY_ROLE_TO_TS_KEY.update(
    {
        ResourceRole.DEFAULT: str(TextGeneration.default),
        ResourceRole.STRONG:  str(TextGeneration.strong),
        ResourceRole.FAST:    str(TextGeneration.fast),
        ResourceRole.VISION:  str(VisionLanguage.default),
        ResourceRole.EMBED:   str(TextEmbedding.default),
    }
)


# ---------------------------------------------------------------------------
# ResourceManager
# ---------------------------------------------------------------------------


class ResourceManager:
    """Central manager for all Resources.

    Args:
        registry:      ClientRegistry instance. Automatically bridges Adapters.
        tools_dir:     Directory to scan for local tools. Defaults to tools/ next to this file if None.
        auto_discover: If True, scans tools_dir and auto-registers Resources.
        batch_size:    Internal chunk size for predict_batch.
    """

    # Fallback chain: when a TaskSpec has no explicit assignment, try these in order.
    _TASK_FALLBACK: Dict[str, List[TaskSpec]] = {
        str(TextGeneration.fast):    [TextGeneration.default, TextGeneration.strong],
        str(TextGeneration.strong):  [TextGeneration.default],
        str(VisionLanguage.default): [TextGeneration.default],
        str(VisionLanguage.strong):  [TextGeneration.strong, TextGeneration.default],
        # Legacy role:: strings → TaskSpec fallback
        ResourceRole.FAST:   [TextGeneration.default, TextGeneration.strong],
        ResourceRole.STRONG: [TextGeneration.default],
        ResourceRole.VISION: [TextGeneration.default],
    }

    def __init__(
        self,
        registry: Any = None,        # ClientRegistry | None
        tools_dir: Optional[str] = None,
        auto_discover: bool = True,
        batch_size: int = 32,
        gpu_memory_fraction: float = 0.9,
    ) -> None:
        self._registry: Dict[str, BaseResource] = {}
        self._locks: Dict[str, Any] = {}
        self._roles: Dict[str, str] = {}   # role_name → registered resource name
        self._allocator = GpuRoundRobinAllocator()
        self.batch_size: int = batch_size
        self._gpu_cache = GpuCacheManager(memory_fraction=gpu_memory_fraction)

        # 1) Bridge adapters first (and auto-assign roles)
        if registry is not None:
            self._bridge_from_registry(registry)

        # 2) Auto-discover local tools
        if auto_discover:
            self._discover_and_register_tools(tools_dir)

    # ------------------------------------------------------------------
    # Batch size
    # ------------------------------------------------------------------

    def get_batch_size(self) -> int:
        return self.batch_size

    def set_batch_size(self, batch_size: int) -> None:
        logger.info(f"ResourceManager batch_size → {batch_size}")
        self.batch_size = batch_size

    # ------------------------------------------------------------------
    # Registry bridge
    # ------------------------------------------------------------------

    def _bridge_from_registry(self, registry: Any) -> None:
        """Converts and registers all Adapters from ClientRegistry as Resources.

        Also auto-assigns the first registered LLM → ``role::default`` and the
        first registered embedding → ``role::embed`` (only if not already set).
        """
        from cadenza.resource.bridges import EmbeddingAdapterResource, LLMAdapterResource

        llm_names = registry.llm_names()
        for name in llm_names:
            adapter = registry.get_llm(name)
            self.register(LLMAdapterResource(adapter), tool_name=name)
            logger.info(f"Bridged LLM adapter '{name}' → LLMAdapterResource")

        emb_names = registry.embedding_names()
        for name in emb_names:
            adapter = registry.get_embedding(name)
            self.register(EmbeddingAdapterResource(adapter), tool_name=name)
            logger.info(f"Bridged Embedding adapter '{name}' → EmbeddingAdapterResource")

        # Auto-assign TaskSpec roles (user may override with assign() afterwards).
        # Also write the legacy role:: keys so that existing code using
        # ResourceRole.DEFAULT / ResourceRole.EMBED continues to work.
        _tg_default = str(TextGeneration.default)
        _te_default = str(TextEmbedding.default)
        if llm_names and _tg_default not in self._roles:
            self._roles[_tg_default] = llm_names[0]
            self._roles[ResourceRole.DEFAULT] = llm_names[0]
            logger.info(f"Auto-assigned {TextGeneration.default} → '{llm_names[0]}'")

        if emb_names and _te_default not in self._roles:
            self._roles[_te_default] = emb_names[0]
            self._roles[ResourceRole.EMBED] = emb_names[0]
            logger.info(f"Auto-assigned {TextEmbedding.default} → '{emb_names[0]}'")

    # ------------------------------------------------------------------
    # Tool auto-discovery
    # ------------------------------------------------------------------

    def _discover_and_register_tools(self, tools_dir: Optional[str] = None) -> None:
        """Automatically finds and registers BaseResource subclasses from the tools/ directory."""
        if tools_dir is None:
            tools_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools")

        if not os.path.exists(tools_dir):
            logger.warning(f"Tools directory not found: {tools_dir}")
            return

        logger.info(f"Scanning tools in {tools_dir}...")

        for filename in os.listdir(tools_dir):
            if not filename.endswith(".py") or filename == "__init__.py":
                continue
            module_name = filename[:-3]
            file_path = os.path.join(tools_dir, filename)

            try:
                spec = importlib.util.spec_from_file_location(module_name, file_path)
                if spec is None or spec.loader is None:
                    continue
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)  # type: ignore[union-attr]

                for class_name, obj in inspect.getmembers(module, inspect.isclass):
                    if (
                        not issubclass(obj, BaseResource)
                        or obj is BaseResource
                        or obj is BaseAPIResource
                    ):
                        continue
                    try:
                        if hasattr(obj, "get_variants"):
                            variants = obj.get_variants()
                            for key, instance in variants.items():
                                # key may be TaskSpec or legacy str
                                tool_name = str(key)
                                self.register(instance, tool_name=tool_name)
                                logger.info(f"Registered variant: {tool_name}")
                        else:
                            instance = obj()
                            # Use task_spec if declared, else class_name
                            ts = getattr(obj, "task_spec", None)
                            tool_name = str(ts) if ts is not None else class_name
                            self.register(instance, tool_name=tool_name)
                    except Exception as exc:
                        logger.warning(f"Skipped '{class_name}' (init failed): {exc}")

            except Exception as exc:
                logger.error(f"Failed to load module '{filename}': {exc}")

    # ------------------------------------------------------------------
    # Register / retrieve / unload
    # ------------------------------------------------------------------

    def register(self, resource: BaseResource, tool_name: Optional[str] = None) -> None:
        key = tool_name if tool_name else resource.name

        if key in self._registry:
            logger.warning(f"Resource '{key}' already registered. Overwriting.")

        assigned_device = self._allocator.get_next_device()
        resource.device = assigned_device
        resource.rm = self

        if isinstance(resource, BaseAPIResource):
            self._locks[key] = nullcontext()
        else:
            self._locks[key] = threading.Lock()

        self._registry[key] = resource
        dev_str = "CPU" if assigned_device < 0 else f"GPU {assigned_device}"
        logger.info(f"Registered '{key}' (model={resource.name}) on {dev_str}")

    # ------------------------------------------------------------------
    # Role management
    # ------------------------------------------------------------------

    def assign(self, spec: "TaskSpec", resource_name: str) -> "ResourceManager":
        """Map a TaskSpec to an already-registered resource.

        Args:
            spec:          A TaskSpec, e.g. ``TextGeneration.default``.
            resource_name: The name under which the resource was registered.

        Returns:
            ``self`` for method chaining.

        Example::

            rm.assign(TextGeneration.default, "my-gpt4o-mini") \\
              .assign(TextGeneration.strong,  "my-gpt4o") \\
              .assign(VisionLanguage.default, "my-gpt4o-vision")
        """
        key = str(spec)
        if resource_name not in self._registry:
            raise KeyError(
                f"Cannot assign '{spec}': resource '{resource_name}' is not registered."
            )
        self._roles[key] = resource_name
        logger.info(f"Assigned '{spec}' → '{resource_name}'")
        return self

    def assign_role(self, role: str, resource_name: str) -> "ResourceManager":
        """Deprecated: use assign() with a TaskSpec instead.

        Kept for backward compatibility. Maps a legacy ``role::`` string (or any
        string key) to a registered resource.  Also writes the corresponding
        TaskSpec key so that fallback chains based on TaskSpec work correctly.
        """
        if resource_name not in self._registry:
            raise KeyError(
                f"Cannot assign role '{role}': resource '{resource_name}' is not registered."
            )
        self._roles[role] = resource_name
        # Mirror into the TaskSpec namespace for cross-namespace fallbacks.
        ts_key = _LEGACY_ROLE_TO_TS_KEY.get(role)
        if ts_key:
            self._roles[ts_key] = resource_name
        logger.info(f"Assigned role '{role}' → '{resource_name}'")
        return self

    def _resolve(self, name: "Any") -> Optional[str]:
        """Resolve a name or TaskSpec to an actual registry key.

        Priority:
        1. Exact match in ``_registry`` (works for both string keys and TaskSpec str)
        2. Role/spec lookup in ``_roles`` with fallback chain
        3. Returns ``None`` if unresolvable.
        """
        # Normalise to string key
        key = str(name) if isinstance(name, TaskSpec) else name

        if key in self._registry:
            return key

        # Look up in _roles with fallback chain
        fallback_specs = self._TASK_FALLBACK.get(key, [])
        chain = [key] + [str(s) for s in fallback_specs]
        for k in chain:
            if k in self._roles:
                return self._roles[k]
        return None

    def get(self, name: "Any") -> BaseResource:
        """Retrieve a resource by name or TaskSpec.

        Args:
            name: Registry key (str), class name (str), or TaskSpec object.
        """
        resolved = self._resolve(name)
        if resolved is None:
            raise KeyError(
                f"Resource '{name}' not found. Available: {list(self._registry.keys())}"
            )
        resource = self._registry[resolved]
        resource.setup_lock(self._locks[resolved])
        return resource

    def list_names(self) -> List[str]:
        return list(self._registry.keys())

    def unload(self, name: str) -> None:
        self.get(name).unload()

    # ------------------------------------------------------------------
    # Status output
    # ------------------------------------------------------------------

    def print_status(self) -> None:
        total = len(self._registry)
        print(f"\nResourceManager Status [Total: {total}]")
        print("=" * 80)
        print(f"| {'Resource Name':<30} | {'Type':<6} | {'Device':<8} | {'Status':<12} |")
        print("|" + "-" * 32 + "|" + "-" * 8 + "|" + "-" * 10 + "|" + "-" * 14 + "|")

        for name, res in self._registry.items():
            r_type = "API" if isinstance(res, BaseAPIResource) else "Local"
            if r_type == "API":
                dev_str = "-"
            else:
                dev_str = "CPU" if getattr(res, "device", -1) < 0 else f"GPU {res.device}"
            status = "Ready" if getattr(res, "_is_initialized", False) else "Unloaded"
            print(f"| {name:<30} | {r_type:<6} | {dev_str:<8} | {status:<12} |")

        print("=" * 80 + "\n")

    # ------------------------------------------------------------------
    # Resource description generation (for system prompts)
    # ------------------------------------------------------------------

    def get_all_resource_descriptions(self, scope: str = "all") -> str:
        """Returns descriptions of all registered Resources as a single string.

        Args:
            scope: "all" | "api_only" | "exclude_api"
        """
        if not self._registry:
            return "No resources registered."

        usage_guide = (
            "### GLOBAL API USAGE GUIDE\n"
            "All tools are managed by a `ResourceManager` instance.\n\n"
            "```python\n"
            "import pandas as pd\n\n"
            "# 1) Retrieve the tool by name\n"
            "tool = rm.get('ToolName')\n\n"
            "# 2) Call predict_batch\n"
            "df = pd.DataFrame({'text': ['sample text']})\n"
            "preds = tool.predict_batch(df)\n\n"
            "# 3) Access output columns\n"
            "result = preds['response']   # or 'embedding', etc.\n"
            "```\n"
            "\n--- AVAILABLE TOOLS ---\n"
        )

        descriptions = [usage_guide]

        for tool_name, resource in self._registry.items():
            is_api = isinstance(resource, BaseAPIResource)
            if scope == "api_only" and not is_api:
                continue
            if scope == "exclude_api" and is_api:
                continue

            try:
                tool_def = resource.get_tool_definition()
                tool_def["function"]["name"] = tool_name
                func_def = tool_def["function"]
                block = f"### Tool Name: {func_def['name']}\n{func_def['description']}\n"
                descriptions.append(block)
            except Exception as exc:
                descriptions.append(f"### Tool Name: {tool_name}\n(Error: {exc})")

        if len(descriptions) == 1:
            return "No matching resources found for the specified scope."

        return "\n\n".join(descriptions)

    # ------------------------------------------------------------------
    # Usage snapshot (for CostTracker)
    # ------------------------------------------------------------------

    def get_global_usage_snapshot(self) -> Dict[str, Any]:
        """Returns a snapshot of accumulated usage for all registered Resources.

        Return format::

            {
                "gpt-4o": {
                    "type": "api",
                    "cost_usd": 0.0012,
                    "prompt_tokens": 500,
                    "completion_tokens": 200,
                    "runtime_seconds": 1.23,
                },
                "BertNerResource": {
                    "type": "local",
                    "runtime_seconds": 0.87,
                },
            }
        """
        from cadenza.resource.bridges import EmbeddingAdapterResource, LLMAdapterResource

        snapshot: Dict[str, Any] = {}
        for name, resource in self._registry.items():
            if isinstance(resource, (LLMAdapterResource, EmbeddingAdapterResource)):
                snapshot[name] = {
                    "type": "api",
                    "cost_usd": resource._accumulated_cost_usd,
                    "prompt_tokens": resource._accumulated_prompt_tokens,
                    "completion_tokens": resource._accumulated_completion_tokens,
                    "runtime_seconds": resource._accumulated_runtime_seconds,
                }
            else:
                snapshot[name] = {
                    "type": "local",
                    "runtime_seconds": resource._accumulated_runtime_seconds,
                }
        return snapshot

    def track_cost(
        self,
        include_local: bool = False,
        gpu_hourly_rate: float = 0.71,
    ) -> CostTracker:
        """Returns a cost-tracking context manager.

        Args:
            include_local:    If True, also includes local model GPU server cost (runtime × hourly rate).
            gpu_hourly_rate:  Hourly cost of the GPU server (USD). Default $0.71 (NCasT4_v3 basis).
        """
        return CostTracker(self, include_local=include_local, gpu_hourly_rate=gpu_hourly_rate)


# ---------------------------------------------------------------------------
# Module-level resource manager (for kernel code compatibility)
# ---------------------------------------------------------------------------

CADENZA_RESOURCE_MANAGER: Optional["ResourceManager"] = None


def set_resource_manager(rm: "ResourceManager") -> None:
    """Set the module-level resource manager used by catalog kernel code.

    Kernel files (catalog/impls/Op*/*/v1.py) import CADENZA_RESOURCE_MANAGER
    from this module. Call this once at application startup after constructing
    your ResourceManager instance.

    Example::

        from cadenza.resource.resource_manager import ResourceManager, set_resource_manager

        rm = ResourceManager(registry=my_registry, auto_discover=True)
        set_resource_manager(rm)
    """
    global CADENZA_RESOURCE_MANAGER
    CADENZA_RESOURCE_MANAGER = rm
