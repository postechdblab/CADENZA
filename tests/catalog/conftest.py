"""Shared fixtures and helpers for catalog contract tests."""
from __future__ import annotations

import pytest
import pandas as pd
from typing import Callable, List, Tuple

from cadenza.catalog.catalog import (
    CADENZA_CATALOG,
    CadenzaCatalog,
    LogicalOpSpec,
    PhysicalImplSpec,
)
from cadenza.catalog.operators import register_all_operators
from cadenza.common.params import (
    CategoricalParamSpec,
    StringListParamSpec,
)

# ---------------------------------------------------------------------------
# Catalog with physical operators registered
# ---------------------------------------------------------------------------

def _load_catalog() -> CadenzaCatalog:
    """Return CADENZA_CATALOG with all PhysicalOperators registered."""
    # register_all_operators is idempotent when called on an already-registered
    # catalog because each logical_name can appear multiple times in physical_impls;
    # but to keep tests clean we only call it if not yet registered.
    if not CADENZA_CATALOG.physical_impls:
        register_all_operators(CADENZA_CATALOG)
    return CADENZA_CATALOG


# Module-level: load once per session
_catalog = _load_catalog()


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def all_specs() -> List[LogicalOpSpec]:
    """Return all registered LogicalOpSpecs."""
    return list(_catalog.logical_ops.values())


def all_impls() -> List[Tuple[LogicalOpSpec, str, Callable]]:
    """Return (spec, backend, execute_fn) for every physical impl."""
    results = []
    for spec_name, impls in _catalog.physical_impls.items():
        spec = _catalog.logical_ops.get(spec_name)
        if spec is None:
            continue
        for impl in impls:
            fn = _load_execute_fn(impl)
            results.append((spec, impl.backend, fn))
    return results


def _load_execute_fn(impl: PhysicalImplSpec) -> Callable:
    """Return the execute() callable for a PhysicalImplSpec."""
    if impl.operator is not None:
        return impl.operator.execute
    # Legacy fallback for kernel_code-based impls
    env: dict = {}
    exec(impl.kernel_code, env, env)  # noqa: S102
    return env["execute"]


def make_input_df(spec: LogicalOpSpec, n_rows: int = 3) -> pd.DataFrame:
    """Build a minimal input DataFrame from spec.bindings."""
    data: dict = {}
    for slot, dtype in spec.bindings.items():
        if dtype == "string":
            data[slot] = ["The quick brown fox jumps over the lazy dog."] * n_rows
        elif dtype == "image":
            # Tiny 1x1 PNG bytes (valid PNG header)
            data[slot] = [
                b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01"
                b"\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00\x00"
                b"\x00\x0cIDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05\x18"
                b"\xd8N\x00\x00\x00\x00IEND\xaeB`\x82"
            ] * n_rows
        elif dtype == "audio":
            data[slot] = [b"\x00" * 44] * n_rows  # 44-byte null audio
        else:
            data[slot] = [None] * n_rows
    return pd.DataFrame(data)


def make_params(spec: LogicalOpSpec) -> dict:
    """Build a default params dict from spec.const_params."""
    params: dict = {}
    for name, p in spec.const_params.items():
        if isinstance(p, CategoricalParamSpec):
            params[name] = p.choices[0]
        elif isinstance(p, StringListParamSpec):
            params[name] = ["CATEGORY_A", "CATEGORY_B"]
        else:
            params[name] = "test instruction"
    return params


# ---------------------------------------------------------------------------
# Pytest fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def rm():
    """Real CADENZA_RESOURCE_MANAGER.

    When no models are loaded, execute()'s try/except returns (df_with_NAs, err_str).
    When models are loaded (integration), real predictions are used.
    """
    from cadenza.resource.resource_manager import CADENZA_RESOURCE_MANAGER
    return CADENZA_RESOURCE_MANAGER


@pytest.fixture(scope="session")
def catalog() -> CadenzaCatalog:
    return _catalog
