"""Tier B: execute() contract tests.

Tests verify that execute(df, params, rm) satisfies the interface and schema
contracts defined in each operator's LogicalOpSpec.

Parametrized over all (spec, backend) pairs loaded from the physical impls manifest.

Tier B-1~3: interface / edge-case / schema — always runnable (real RM, no models loaded).
Tier B-4:   value constraints — @pytest.mark.integration (requires loaded models).
"""
from __future__ import annotations

import re
import pytest
import pandas as pd
from typing import Callable, List, Tuple

from cadenza.catalog.catalog import LogicalOpSpec
from cadenza.resource.resource_manager import CADENZA_RESOURCE_MANAGER

from tests.catalog.conftest import (
    all_impls,
    make_input_df,
    make_params,
)

# ---------------------------------------------------------------------------
# Parametrize: collect all (spec, backend, execute_fn)
# ---------------------------------------------------------------------------

_ALL_IMPLS: List[Tuple[LogicalOpSpec, str, Callable]] = all_impls()

def _impl_ids(impls: List[Tuple[LogicalOpSpec, str, Callable]]) -> List[str]:
    return [f"{spec.name}::{backend}" for spec, backend, _ in impls]


_UPPER_SNAKE_RE = re.compile(r"^[A-Z][A-Z0-9]*(_[A-Z][A-Z0-9]*)*$")

_rm = CADENZA_RESOURCE_MANAGER


# ---------------------------------------------------------------------------
# Tier B-1: Interface contract — (df, err_str) tuple
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("spec,backend,execute_fn", _ALL_IMPLS, ids=_impl_ids(_ALL_IMPLS))
def test_b01_returns_tuple(spec, backend, execute_fn):
    df = make_input_df(spec)
    params = make_params(spec)
    result = execute_fn(df, params, _rm)
    assert isinstance(result, tuple), (
        f"{spec.name}::{backend}: execute() must return a tuple, got {type(result)}"
    )


@pytest.mark.parametrize("spec,backend,execute_fn", _ALL_IMPLS, ids=_impl_ids(_ALL_IMPLS))
def test_b02_returns_two_element_tuple(spec, backend, execute_fn):
    df = make_input_df(spec)
    params = make_params(spec)
    result = execute_fn(df, params, _rm)
    assert len(result) == 2, (
        f"{spec.name}::{backend}: execute() must return 2-tuple (df, err), got length {len(result)}"
    )


@pytest.mark.parametrize("spec,backend,execute_fn", _ALL_IMPLS, ids=_impl_ids(_ALL_IMPLS))
def test_b03_first_element_is_dataframe_or_none(spec, backend, execute_fn):
    df = make_input_df(spec)
    params = make_params(spec)
    out_df, _ = execute_fn(df, params, _rm)
    assert out_df is None or isinstance(out_df, pd.DataFrame), (
        f"{spec.name}::{backend}: first return element must be DataFrame or None, got {type(out_df)}"
    )


@pytest.mark.parametrize("spec,backend,execute_fn", _ALL_IMPLS, ids=_impl_ids(_ALL_IMPLS))
def test_b04_second_element_is_str_or_none(spec, backend, execute_fn):
    df = make_input_df(spec)
    params = make_params(spec)
    _, err = execute_fn(df, params, _rm)
    assert err is None or isinstance(err, str), (
        f"{spec.name}::{backend}: second return element must be str or None, got {type(err)}"
    )


@pytest.mark.parametrize("spec,backend,execute_fn", _ALL_IMPLS, ids=_impl_ids(_ALL_IMPLS))
def test_b05_no_exception_raised(spec, backend, execute_fn):
    """Most important contract: execute() must never raise — always return (df, err)."""
    df = make_input_df(spec)
    params = make_params(spec)
    try:
        execute_fn(df, params, _rm)
    except Exception as exc:
        pytest.fail(
            f"{spec.name}::{backend}: execute() raised {type(exc).__name__}: {exc}"
        )


# ---------------------------------------------------------------------------
# Tier B-2: Input edge cases
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("spec,backend,execute_fn", _ALL_IMPLS, ids=_impl_ids(_ALL_IMPLS))
def test_b06_empty_dataframe_no_crash(spec, backend, execute_fn):
    """0-row input must not crash."""
    data = {slot: [] for slot in spec.bindings}
    df = pd.DataFrame(data)
    params = make_params(spec)
    try:
        result = execute_fn(df, params, _rm)
        assert isinstance(result, tuple) and len(result) == 2
    except Exception as exc:
        pytest.fail(
            f"{spec.name}::{backend}: execute() raised on empty DataFrame: "
            f"{type(exc).__name__}: {exc}"
        )


@pytest.mark.parametrize("spec,backend,execute_fn", _ALL_IMPLS, ids=_impl_ids(_ALL_IMPLS))
def test_b07_missing_binding_columns_returns_error_not_raise(spec, backend, execute_fn):
    """Missing required columns → err str returned, no exception."""
    df = pd.DataFrame()  # no columns at all
    params = make_params(spec)
    try:
        result = execute_fn(df, params, _rm)
        assert isinstance(result, tuple) and len(result) == 2, (
            f"{spec.name}::{backend}: must return 2-tuple even with missing columns"
        )
    except Exception as exc:
        pytest.fail(
            f"{spec.name}::{backend}: execute() raised instead of returning error string: "
            f"{type(exc).__name__}: {exc}"
        )


@pytest.mark.parametrize("spec,backend,execute_fn", _ALL_IMPLS, ids=_impl_ids(_ALL_IMPLS))
def test_b08_all_none_input_no_crash(spec, backend, execute_fn):
    """All-None input values must not crash."""
    data = {slot: [None] * 3 for slot in spec.bindings}
    df = pd.DataFrame(data)
    params = make_params(spec)
    try:
        result = execute_fn(df, params, _rm)
        assert isinstance(result, tuple) and len(result) == 2
    except Exception as exc:
        pytest.fail(
            f"{spec.name}::{backend}: execute() raised on all-None input: "
            f"{type(exc).__name__}: {exc}"
        )


# ---------------------------------------------------------------------------
# Tier B-3: Output schema contract
# ---------------------------------------------------------------------------

def _get_output_df(spec, backend, execute_fn, df=None, params=None):
    """Call execute and return the output DataFrame (may be None on model error)."""
    if df is None:
        df = make_input_df(spec)
    if params is None:
        params = make_params(spec)
    out_df, _err = execute_fn(df, params, _rm)
    return out_df


@pytest.mark.parametrize("spec,backend,execute_fn", _ALL_IMPLS, ids=_impl_ids(_ALL_IMPLS))
def test_b09_output_columns_present(spec, backend, execute_fn):
    """All declared output columns must exist in the result DataFrame."""
    out_df = _get_output_df(spec, backend, execute_fn)
    if out_df is None:
        pytest.skip(f"{spec.name}::{backend}: execute() returned None df (model not loaded)")
    expected_cols = {c.name for c in spec.outputs}
    actual_cols = set(out_df.columns)
    missing = expected_cols - actual_cols
    assert not missing, (
        f"{spec.name}::{backend}: output DataFrame missing columns: {missing} "
        f"(actual: {sorted(actual_cols)})"
    )


@pytest.mark.parametrize("spec,backend,execute_fn", _ALL_IMPLS, ids=_impl_ids(_ALL_IMPLS))
def test_b10_output_column_names_exact(spec, backend, execute_fn):
    """Output column names must exactly match spec (extra columns are allowed)."""
    out_df = _get_output_df(spec, backend, execute_fn)
    if out_df is None:
        pytest.skip(f"{spec.name}::{backend}: execute() returned None df (model not loaded)")
    expected_cols = {c.name for c in spec.outputs}
    actual_cols = set(out_df.columns)
    missing = expected_cols - actual_cols
    assert not missing, (
        f"{spec.name}::{backend}: declared output columns {missing} are absent "
        f"(extra columns are OK). Actual: {sorted(actual_cols)}"
    )


# ---------------------------------------------------------------------------
# Tier B-4: Value constraint tests  (@pytest.mark.integration)
# Require models to be loaded in the resource manager.
# ---------------------------------------------------------------------------

@pytest.mark.integration
@pytest.mark.parametrize("spec,backend,execute_fn", _ALL_IMPLS, ids=_impl_ids(_ALL_IMPLS))
def test_b11_score_values_in_range(spec, backend, execute_fn):
    """All score/score-like columns must be in [0.0, 1.0]."""
    out_df = _get_output_df(spec, backend, execute_fn)
    if out_df is None:
        pytest.skip("No output df")
    for col in spec.outputs:
        if col.range == (0.0, 1.0) and col.name in out_df.columns:
            series = out_df[col.name].dropna()
            if series.empty:
                continue
            lo, hi = col.range
            assert series.between(lo, hi).all(), (
                f"{spec.name}::{backend}: column '{col.name}' has values outside [{lo}, {hi}]: "
                f"{series[~series.between(lo, hi)].tolist()}"
            )


@pytest.mark.integration
@pytest.mark.parametrize("spec,backend,execute_fn", _ALL_IMPLS, ids=_impl_ids(_ALL_IMPLS))
def test_b12_fixed_enum_column_values(spec, backend, execute_fn):
    """Columns with fixed 'enum' must only contain values from that enum."""
    out_df = _get_output_df(spec, backend, execute_fn)
    if out_df is None:
        pytest.skip("No output df")
    for col in spec.outputs:
        if col.enum is not None and col.name in out_df.columns:
            series = out_df[col.name].dropna()
            if series.empty:
                continue
            invalid = series[~series.isin(col.enum)]
            assert invalid.empty, (
                f"{spec.name}::{backend}: column '{col.name}' contains values not in enum "
                f"{col.enum}: {invalid.tolist()}"
            )


@pytest.mark.integration
@pytest.mark.parametrize("spec,backend,execute_fn", _ALL_IMPLS, ids=_impl_ids(_ALL_IMPLS))
def test_b13_enum_from_param_column_values(spec, backend, execute_fn):
    """Columns with enum_from_param must only contain values from the param list."""
    params = make_params(spec)
    out_df = _get_output_df(spec, backend, execute_fn, params=params)
    if out_df is None:
        pytest.skip("No output df")
    for col in spec.outputs:
        if col.enum_from_param is not None and col.name in out_df.columns:
            allowed = params.get(col.enum_from_param, [])
            if not allowed:
                continue
            series = out_df[col.name].dropna()
            if series.empty:
                continue
            invalid = series[~series.isin(allowed)]
            assert invalid.empty, (
                f"{spec.name}::{backend}: column '{col.name}' (enum_from_param='{col.enum_from_param}') "
                f"contains values not in params list {allowed}: {invalid.tolist()}"
            )


@pytest.mark.integration
@pytest.mark.parametrize("spec,backend,execute_fn", _ALL_IMPLS, ids=_impl_ids(_ALL_IMPLS))
def test_b14_enum_by_param_column_values(spec, backend, execute_fn):
    """Columns with enum_by_param: {choice_val: [allowed_enums]}.
    Values must match the enum list for the chosen CategoricalParam value.
    """
    from cadenza.common.params import CategoricalParamSpec as _CatSpec
    params = make_params(spec)
    out_df = _get_output_df(spec, backend, execute_fn, params=params)
    if out_df is None:
        pytest.skip("No output df")
    for col in spec.outputs:
        if col.enum_by_param is None or col.name not in out_df.columns:
            continue
        # Find which CategoricalParam's chosen value is a key in enum_by_param
        for param_name, p in spec.const_params.items():
            if not isinstance(p, _CatSpec):
                continue
            chosen_val = params.get(param_name)
            if chosen_val not in col.enum_by_param:
                continue
            allowed = col.enum_by_param[chosen_val]
            series = out_df[col.name].dropna()
            if series.empty:
                continue
            invalid = series[~series.isin(allowed)]
            assert invalid.empty, (
                f"{spec.name}::{backend}: column '{col.name}' with {param_name}='{chosen_val}' "
                f"contains values not in {allowed}: {invalid.tolist()}"
            )
            break  # found the governing param


@pytest.mark.integration
@pytest.mark.parametrize("spec,backend,execute_fn", _ALL_IMPLS, ids=_impl_ids(_ALL_IMPLS))
def test_b15_upper_snake_case_style(spec, backend, execute_fn):
    """Columns with style=UPPER_SNAKE_CASE must match ^[A-Z][A-Z0-9]*(_[A-Z][A-Z0-9]*)*$."""
    from cadenza.catalog.catalog import UPPER_SNAKE
    out_df = _get_output_df(spec, backend, execute_fn)
    if out_df is None:
        pytest.skip("No output df")
    for col in spec.outputs:
        if col.style == UPPER_SNAKE and col.name in out_df.columns:
            series = out_df[col.name].dropna()
            if series.empty:
                continue
            invalid = series[~series.str.match(_UPPER_SNAKE_RE)]
            assert invalid.empty, (
                f"{spec.name}::{backend}: column '{col.name}' (UPPER_SNAKE_CASE) "
                f"contains invalid values: {invalid.tolist()}"
            )


@pytest.mark.integration
@pytest.mark.parametrize("spec,backend,execute_fn", _ALL_IMPLS, ids=_impl_ids(_ALL_IMPLS))
def test_b16_bbox_structure(spec, backend, execute_fn):
    """bbox columns: [x1,y1,x2,y2], values in [0,1], x1<=x2, y1<=y2."""
    out_df = _get_output_df(spec, backend, execute_fn)
    if out_df is None:
        pytest.skip("No output df")
    for col in spec.outputs:
        if col.dtype != "bbox" or col.name not in out_df.columns:
            continue
        for i, val in enumerate(out_df[col.name].dropna()):
            assert isinstance(val, (list, tuple)) and len(val) == 4, (
                f"{spec.name}::{backend}: bbox column '{col.name}' row {i} must be 4-element list, got {val!r}"
            )
            x1, y1, x2, y2 = val
            for v in (x1, y1, x2, y2):
                assert 0.0 <= v <= 1.0, (
                    f"{spec.name}::{backend}: bbox column '{col.name}' row {i} "
                    f"value {v} out of [0,1]: {val}"
                )
            assert x1 <= x2, (
                f"{spec.name}::{backend}: bbox column '{col.name}' row {i} x1>x2: {val}"
            )
            assert y1 <= y2, (
                f"{spec.name}::{backend}: bbox column '{col.name}' row {i} y1>y2: {val}"
            )


@pytest.mark.integration
@pytest.mark.parametrize("spec,backend,execute_fn", _ALL_IMPLS, ids=_impl_ids(_ALL_IMPLS))
def test_b17_point_structure(spec, backend, execute_fn):
    """point columns: [x,y], values in [0,1]."""
    out_df = _get_output_df(spec, backend, execute_fn)
    if out_df is None:
        pytest.skip("No output df")
    for col in spec.outputs:
        if col.dtype != "point" or col.name not in out_df.columns:
            continue
        for i, val in enumerate(out_df[col.name].dropna()):
            assert isinstance(val, (list, tuple)) and len(val) == 2, (
                f"{spec.name}::{backend}: point column '{col.name}' row {i} must be 2-element list, got {val!r}"
            )
            x, y = val
            for v in (x, y):
                assert 0.0 <= v <= 1.0, (
                    f"{spec.name}::{backend}: point column '{col.name}' row {i} "
                    f"value {v} out of [0,1]: {val}"
                )


@pytest.mark.integration
@pytest.mark.parametrize("spec,backend,execute_fn", _ALL_IMPLS, ids=_impl_ids(_ALL_IMPLS))
def test_b18_vector_structure(spec, backend, execute_fn):
    """vector columns: list of floats."""
    out_df = _get_output_df(spec, backend, execute_fn)
    if out_df is None:
        pytest.skip("No output df")
    for col in spec.outputs:
        if col.dtype != "vector" or col.name not in out_df.columns:
            continue
        for i, val in enumerate(out_df[col.name].dropna()):
            assert isinstance(val, (list, tuple)), (
                f"{spec.name}::{backend}: vector column '{col.name}' row {i} must be a list, got {type(val)}"
            )
            for j, elem in enumerate(val):
                assert isinstance(elem, (int, float)), (
                    f"{spec.name}::{backend}: vector column '{col.name}' row {i} elem {j} "
                    f"must be numeric, got {type(elem)}: {elem!r}"
                )


@pytest.mark.integration
@pytest.mark.parametrize("spec,backend,execute_fn", _ALL_IMPLS, ids=_impl_ids(_ALL_IMPLS))
def test_b19_flat_map_idx_columns_nonnegative(spec, backend, execute_fn):
    """FLAT_MAP: *_idx columns must be 0-based non-negative integers."""
    if spec.op_type != "FLAT_MAP":
        return
    out_df = _get_output_df(spec, backend, execute_fn)
    if out_df is None:
        pytest.skip("No output df")
    for col in spec.outputs:
        if col.name.endswith("_idx") and col.name in out_df.columns:
            series = out_df[col.name].dropna()
            if series.empty:
                continue
            assert series.dtype.kind in ("i", "u"), (
                f"{spec.name}::{backend}: idx column '{col.name}' should be integer dtype, got {series.dtype}"
            )
            assert (series >= 0).all(), (
                f"{spec.name}::{backend}: idx column '{col.name}' has negative values: "
                f"{series[series < 0].tolist()}"
            )
