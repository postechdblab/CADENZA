"""Base classes for the Resource system.

BaseResource[InputModelT, OutputModelT]:
  - predict_batch(df) → df interface
  - Pydantic schema validation
  - Lazy init + thread-safe (Lock)
  - GPU device management (device: int, -1 = CPU)
  - Batch size splitting (see rm.get_batch_size())

BaseAPIResource(BaseResource):
  - Subclass for API-based resources
  - unload() is a no-op (no memory release needed)

DictCompatibleModel(BaseModel):
  - __getitem__, get() dictionary compatibility layer
"""
from __future__ import annotations

import logging
import threading
import time
from abc import ABC, abstractmethod
from contextlib import nullcontext
from typing import Any, Dict, Generic, List, Optional, Type, TypeVar, Union
from typing import get_args, get_origin

import pandas as pd
from pydantic import BaseModel

from cadenza.resource.gpu_cache import DEFAULT_ESTIMATED_GPU_BYTES

logger = logging.getLogger(__name__)

InputModelT = TypeVar("InputModelT", bound=BaseModel)
OutputModelT = TypeVar("OutputModelT", bound=BaseModel)


class BaseResource(ABC, Generic[InputModelT, OutputModelT]):
    estimated_gpu_bytes: int = DEFAULT_ESTIMATED_GPU_BYTES

    def __init__(self, name: str, resource_manager: Any = None) -> None:
        self.name = name
        self.rm = resource_manager
        self._model: Optional[Any] = None
        self._is_initialized: bool = False
        self.device: int = -1
        self._lock: Optional[threading.Lock] = None
        self._accumulated_runtime_seconds: float = 0.0
        self._gpu_memory_bytes: int = 0

    def setup_lock(self, lock: Optional[threading.Lock]) -> None:
        self._lock = lock

    # ------------------------------------------------------------------
    # Abstract properties
    # ------------------------------------------------------------------

    @property
    @abstractmethod
    def input_schema(self) -> Type[InputModelT]:
        pass

    @property
    @abstractmethod
    def output_schema(self) -> Type[OutputModelT]:
        pass

    @property
    @abstractmethod
    def base_description(self) -> str:
        pass

    # ------------------------------------------------------------------
    # Concrete properties
    # ------------------------------------------------------------------

    @property
    def model(self) -> Any:
        if not self._is_initialized:
            self.initialize()
        return self._model

    @property
    def description(self) -> str:
        desc = self.base_description
        desc += "\n\n[Input Schema Reference]\n"
        desc += self._format_schema_text(self.input_schema)
        desc += "\n\n[Output Schema Reference]\n"
        desc += "The output will be a list of objects with the following fields:\n"
        desc += self._format_schema_text(self.output_schema)
        return desc

    def _format_schema_text(self, model: Type[BaseModel]) -> str:
        schema_text: List[str] = []

        for field_name, field in model.model_fields.items():
            type_obj = field.annotation
            if type_obj is None:
                type_name = "Any"
            elif hasattr(type_obj, "__name__"):
                type_name = type_obj.__name__
            else:
                type_name = str(type_obj)

            if "List" in str(type_obj):
                type_name = "List"

            desc = field.description if field.description else "No description."
            schema_text.append(f"- {field_name} ({type_name}): {desc}")

            origin = get_origin(type_obj)
            args = get_args(type_obj)

            if origin is list and args and hasattr(args[0], "model_fields"):
                nested_model = args[0]
                schema_text.append(f"  * Items in '{field_name}' contain:")
                for sub_name, sub_field in nested_model.model_fields.items():
                    sub_desc = sub_field.description or "No description."
                    schema_text.append(f"    - {sub_name}: {sub_desc}")

        return "\n".join(schema_text)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        if self._is_initialized:
            return

        cache_mgr = getattr(self.rm, '_gpu_cache', None) if self.rm else None

        if cache_mgr is not None and self.device >= 0:
            # 1. Ensure enough GPU memory (evict if needed)
            evict_targets = cache_mgr.ensure_memory(self.device, self.estimated_gpu_bytes)
            for target in evict_targets:
                self.rm.unload(target)

            # 2. Measure actual GPU memory usage around _load_model
            before = 0
            torch_cuda = None
            try:
                import torch  # type: ignore[import-untyped]
                torch_cuda = torch.cuda
                before = torch_cuda.memory_allocated(self.device)
            except (ImportError, Exception):
                pass

            self._model = self._load_model()
            self._is_initialized = True

            if torch_cuda is not None:
                try:
                    after = torch_cuda.memory_allocated(self.device)
                    self._gpu_memory_bytes = max(after - before, 0)
                except Exception:
                    self._gpu_memory_bytes = 0

            # 3. Register actual size with cache manager
            cache_mgr.register_loaded(self.name, self.device, self._gpu_memory_bytes)
        else:
            self._model = self._load_model()
            self._is_initialized = True

    def unload(self) -> None:
        if self._is_initialized and self._model is not None:
            cache_mgr = getattr(self.rm, '_gpu_cache', None) if self.rm else None
            if cache_mgr is not None and self.device >= 0:
                cache_mgr.notify_unloaded(self.name)

            del self._model
            self._model = None
            self._is_initialized = False
            self._gpu_memory_bytes = 0
            # torch is an optional dependency
            try:
                import torch  # type: ignore[import-untyped]
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
            logger.info(f"Unloaded resource: {self.name}")

    @abstractmethod
    def _load_model(self) -> Any:
        pass

    # ------------------------------------------------------------------
    # predict_batch
    # ------------------------------------------------------------------

    def predict_batch(
        self,
        inputs: Union[pd.DataFrame, List[Dict[str, Any]], Dict[str, Any]],
    ) -> pd.DataFrame:
        """Always returns a pd.DataFrame.

        Input formats:
        - pd.DataFrame  (records per row)
        - List[Dict]    (records per row)
        - Dict          (columnar dict → multiple rows / single record)

        If the input is a DataFrame, the output index is aligned to the input index.
        """
        lock_ctx = self._lock if self._lock is not None else nullcontext()
        with lock_ctx:
            if not self._is_initialized:
                self.initialize()

            # Notify GPU cache manager of access (LRU update)
            cache_mgr = getattr(self.rm, '_gpu_cache', None) if self.rm else None
            if cache_mgr is not None and self._is_initialized:
                cache_mgr.notify_access(self.name)

            # ---- Input normalization ----
            input_is_df = isinstance(inputs, pd.DataFrame)
            if input_is_df:
                df_in = inputs
            elif isinstance(inputs, dict):
                if inputs and all(isinstance(v, list) for v in inputs.values()):
                    df_in = pd.DataFrame(inputs)
                else:
                    df_in = pd.DataFrame([inputs])
            else:
                df_in = pd.DataFrame(list(inputs))

            total = len(df_in)

            # Empty input → empty output (columns based on output_schema)
            try:
                out_cols = list(self.output_schema.model_fields.keys())
            except Exception:
                out_cols = []
            if total == 0:
                idx = df_in.index if input_is_df else None
                return pd.DataFrame(columns=out_cols, index=idx)

            logger.info(f"[{self.name}] Predicting batch of size {total}...")

            # Determine batch size
            batch_size = total
            if getattr(self, "rm", None) is not None:
                try:
                    batch_size = max(int(self.rm.get_batch_size()), 1)
                except Exception:
                    batch_size = total

            rows: List[Dict[str, Any]] = []
            idxs: List[Any] = []

            _t0 = time.perf_counter()
            for i in range(0, total, batch_size):
                chunk = df_in.iloc[i : i + batch_size]
                raw_records = chunk.to_dict(orient="records")

                try:
                    validated = [self.input_schema(**r) for r in raw_records]
                except Exception as exc:
                    raise ValueError(
                        f"Input validation failed for '{self.name}' at batch index {i}: {exc}"
                    ) from exc

                chunk_out = self._predict_batch_impl(validated)

                if not isinstance(chunk_out, list):
                    raise ValueError(
                        f"'{self.name}' _predict_batch_impl must return a list. Got {type(chunk_out)}"
                    )
                if len(chunk_out) != len(chunk):
                    raise ValueError(
                        f"'{self.name}' output length mismatch: "
                        f"got {len(chunk_out)} but expected {len(chunk)}"
                    )

                for o in chunk_out:
                    if isinstance(o, dict):
                        rows.append(o)
                    elif hasattr(o, "model_dump"):  # pydantic v2
                        rows.append(o.model_dump())
                    elif hasattr(o, "dict"):  # pydantic v1
                        rows.append(o.dict())
                    else:
                        rows.append(dict(o))  # type: ignore[call-overload]

                idxs.extend(chunk.index.tolist())
            self._accumulated_runtime_seconds += time.perf_counter() - _t0

            out_df = pd.DataFrame(rows, index=idxs)

            # Sort column order
            if out_cols:
                ordered = [c for c in out_cols if c in out_df.columns]
                rest = [c for c in out_df.columns if c not in ordered]
                out_df = out_df[ordered + rest]

            # Index policy
            if input_is_df:
                out_df = out_df.reindex(inputs.index)
            else:
                out_df = out_df.reset_index(drop=True)

            return out_df

    @abstractmethod
    def _predict_batch_impl(
        self, inputs: List[InputModelT]
    ) -> List[OutputModelT]:
        pass

    # ------------------------------------------------------------------
    # Tool definition
    # ------------------------------------------------------------------

    def get_tool_definition(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
            },
        }

    # ------------------------------------------------------------------
    # Image loading helper (used by image tools)
    # ------------------------------------------------------------------

    def _load_image(self, img_input: Any) -> Any:  # returns PIL.Image
        try:
            from PIL import Image  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError("Pillow is required for image loading.") from exc

        if hasattr(img_input, "convert"):  # already PIL Image
            return img_input.convert("RGB")

        if isinstance(img_input, str):
            if img_input.startswith("http://") or img_input.startswith("https://"):
                import requests  # type: ignore[import-untyped]
                return Image.open(requests.get(img_input, stream=True).raw).convert("RGB")
            else:
                return Image.open(img_input).convert("RGB")

        raise ValueError(f"Unsupported image input type: {type(img_input)}")


# ---------------------------------------------------------------------------
# BaseAPIResource
# ---------------------------------------------------------------------------


class BaseAPIResource(BaseResource[InputModelT, OutputModelT]):
    """API-based resource (Azure OpenAI, etc.).

    Since no memory release is needed, unload() is a no-op.
    """

    def unload(self) -> None:
        pass  # API resource: no-op


# ---------------------------------------------------------------------------
# DictCompatibleModel
# ---------------------------------------------------------------------------


class DictCompatibleModel(BaseModel):
    """Pydantic model that integrates naturally with pandas DataFrames.

    Allows access in the form preds['column_name'].
    """

    def __getitem__(self, key: str) -> Any:
        try:
            return getattr(self, key)
        except AttributeError:
            raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)
