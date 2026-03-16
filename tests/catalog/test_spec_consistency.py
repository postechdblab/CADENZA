"""Tier A: LogicalOpSpec internal consistency tests.

These tests only read CADENZA_CATALOG's LogicalOpSpec objects.
No execute() calls are made.

Each test is parametrized over all registered specs (~32 ops).
"""
from __future__ import annotations

import re
from typing import List

import pytest

from cadenza.catalog.catalog import (
    DType,
    LogicalOpSpec,
    UPPER_SNAKE,
)
from cadenza.common.params import CategoricalParamSpec

from tests.catalog.conftest import all_specs

_LOWER_SNAKE_RE = re.compile(r"^[a-z][a-z0-9]*(_[a-z0-9]+)*$")
_VALID_DTYPES: List[DType] = [
    "string", "int", "float", "bool",
    "any", "image", "bbox", "point", "vector", "audio",
]


# ---------------------------------------------------------------------------
# Parametrize helpers
# ---------------------------------------------------------------------------

def _spec_ids(specs: List[LogicalOpSpec]) -> List[str]:
    return [s.name for s in specs]


_ALL_SPECS = all_specs()


# ---------------------------------------------------------------------------
# A-01: score columns → dtype=float, range=(0.0, 1.0)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("spec", _ALL_SPECS, ids=_spec_ids(_ALL_SPECS))
def test_a01_score_column_dtype_and_range(spec: LogicalOpSpec):
    for col in spec.outputs:
        if col.name == "score" or col.name.endswith("_score"):
            assert col.dtype == "float", (
                f"{spec.name}: column '{col.name}' should be dtype=float"
            )
            assert col.range is not None, (
                f"{spec.name}: column '{col.name}' must declare a range"
            )
            lo, hi = col.range
            assert lo == 0.0 and hi == 1.0, (
                f"{spec.name}: column '{col.name}' range must be (0.0, 1.0), got ({lo}, {hi})"
            )


# ---------------------------------------------------------------------------
# A-02: *_idx columns → dtype=int
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("spec", _ALL_SPECS, ids=_spec_ids(_ALL_SPECS))
def test_a02_idx_column_dtype_int(spec: LogicalOpSpec):
    for col in spec.outputs:
        if col.name.endswith("_idx"):
            assert col.dtype == "int", (
                f"{spec.name}: column '{col.name}' (ends in _idx) should be dtype=int"
            )


# ---------------------------------------------------------------------------
# A-03: bbox columns → fmt="xyxy_norm_0_1"
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("spec", _ALL_SPECS, ids=_spec_ids(_ALL_SPECS))
def test_a03_bbox_column_fmt(spec: LogicalOpSpec):
    for col in spec.outputs:
        if col.dtype == "bbox":
            assert col.fmt == "xyxy_norm_0_1", (
                f"{spec.name}: bbox column '{col.name}' must have fmt='xyxy_norm_0_1', got {col.fmt!r}"
            )


# ---------------------------------------------------------------------------
# A-04: point columns → fmt="xy_norm_0_1"
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("spec", _ALL_SPECS, ids=_spec_ids(_ALL_SPECS))
def test_a04_point_column_fmt(spec: LogicalOpSpec):
    for col in spec.outputs:
        if col.dtype == "point":
            assert col.fmt == "xy_norm_0_1", (
                f"{spec.name}: point column '{col.name}' must have fmt='xy_norm_0_1', got {col.fmt!r}"
            )


# ---------------------------------------------------------------------------
# A-05: vector columns → fmt="float_list"
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("spec", _ALL_SPECS, ids=_spec_ids(_ALL_SPECS))
def test_a05_vector_column_fmt(spec: LogicalOpSpec):
    for col in spec.outputs:
        if col.dtype == "vector":
            assert col.fmt == "float_list", (
                f"{spec.name}: vector column '{col.name}' must have fmt='float_list', got {col.fmt!r}"
            )


# ---------------------------------------------------------------------------
# A-06: enum_from_param references must exist in const_params
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("spec", _ALL_SPECS, ids=_spec_ids(_ALL_SPECS))
def test_a06_enum_from_param_reference_exists(spec: LogicalOpSpec):
    for col in spec.outputs:
        if col.enum_from_param is not None:
            assert col.enum_from_param in spec.const_params, (
                f"{spec.name}: column '{col.name}' references enum_from_param="
                f"'{col.enum_from_param}' which is not in const_params "
                f"(available: {list(spec.const_params.keys())})"
            )


# ---------------------------------------------------------------------------
# A-07: enum_by_param keys must all be covered by some CategoricalParamSpec's choices
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("spec", _ALL_SPECS, ids=_spec_ids(_ALL_SPECS))
def test_a07_enum_by_param_keys_covered_by_choices(spec: LogicalOpSpec):
    """enum_by_param structure: {choice_value: [allowed_enum_values]}.
    The keys (choice values) must all appear in at least one CategoricalParamSpec's choices.
    """
    for col in spec.outputs:
        if col.enum_by_param is None:
            continue
        enum_keys = set(col.enum_by_param.keys())
        # Find a CategoricalParamSpec whose choices cover all enum_by_param keys
        cat_params = {
            name: p for name, p in spec.const_params.items()
            if isinstance(p, CategoricalParamSpec)
        }
        assert cat_params, (
            f"{spec.name}: column '{col.name}' has enum_by_param but no CategoricalParamSpec"
        )
        covered = any(enum_keys.issubset(set(p.choices)) for p in cat_params.values())
        assert covered, (
            f"{spec.name}: column '{col.name}' enum_by_param keys {sorted(enum_keys)} "
            f"are not fully covered by any single CategoricalParamSpec. "
            f"Available choices: { {n: p.choices for n, p in cat_params.items()} }"
        )


# ---------------------------------------------------------------------------
# A-08: style=UPPER_SNAKE_CASE columns → dtype=string
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("spec", _ALL_SPECS, ids=_spec_ids(_ALL_SPECS))
def test_a08_upper_snake_style_implies_string_dtype(spec: LogicalOpSpec):
    for col in spec.outputs:
        if col.style == UPPER_SNAKE:
            assert col.dtype == "string", (
                f"{spec.name}: column '{col.name}' has style=UPPER_SNAKE_CASE "
                f"but dtype={col.dtype!r} (expected 'string')"
            )


# ---------------------------------------------------------------------------
# A-09: CategoricalParamSpec must have at least one choice
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("spec", _ALL_SPECS, ids=_spec_ids(_ALL_SPECS))
def test_a09_categorical_param_has_choices(spec: LogicalOpSpec):
    for name, p in spec.const_params.items():
        if isinstance(p, CategoricalParamSpec):
            assert len(p.choices) >= 1, (
                f"{spec.name}: CategoricalParamSpec '{name}' has no choices"
            )


# ---------------------------------------------------------------------------
# A-10: STRUCTURAL FLAT_MAP operators must have at least one int output column
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("spec", _ALL_SPECS, ids=_spec_ids(_ALL_SPECS))
def test_a10_structural_flat_map_has_row_anchor(spec: LogicalOpSpec):
    """STRUCTURAL FLAT_MAP operators split content and must have at least one column
    that anchors each output row: an int index (seg_idx, row_idx, ...) or a
    spatial anchor (bbox/point, e.g. OpImageOCR's bbox).
    Other categories (ATTRIBUTIVE, ASSOCIATIVE) may emit rows without an explicit anchor.
    """
    if spec.op_type != "FLAT_MAP" or spec.category != "STRUCTURAL":
        return
    anchor_cols = [c for c in spec.outputs if c.dtype in ("int", "bbox", "point")]
    assert len(anchor_cols) >= 1, (
        f"{spec.name}: STRUCTURAL FLAT_MAP operator must have at least one row-anchor column "
        f"(int index OR bbox/point), but outputs are: {[c.name for c in spec.outputs]}"
    )


# ---------------------------------------------------------------------------
# A-11: binding dtypes must be in the valid DType list
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("spec", _ALL_SPECS, ids=_spec_ids(_ALL_SPECS))
def test_a11_binding_dtypes_are_valid(spec: LogicalOpSpec):
    for slot, dtype in spec.bindings.items():
        assert dtype in _VALID_DTYPES, (
            f"{spec.name}: binding '{slot}' has dtype={dtype!r} which is not in {_VALID_DTYPES}"
        )


# ---------------------------------------------------------------------------
# A-12: all operator names are unique (global check, not per-spec)
# ---------------------------------------------------------------------------

def test_a12_operator_names_are_unique():
    names = [s.name for s in _ALL_SPECS]
    duplicates = [n for n in names if names.count(n) > 1]
    assert not duplicates, f"Duplicate operator names found: {list(set(duplicates))}"


# ---------------------------------------------------------------------------
# A-13: output column names are all lower_snake_case
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("spec", _ALL_SPECS, ids=_spec_ids(_ALL_SPECS))
def test_a13_output_column_names_lower_snake_case(spec: LogicalOpSpec):
    for col in spec.outputs:
        assert _LOWER_SNAKE_RE.match(col.name), (
            f"{spec.name}: column name '{col.name}' is not lower_snake_case"
        )


# ---------------------------------------------------------------------------
# A-14: numeric range must satisfy low < high
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("spec", _ALL_SPECS, ids=_spec_ids(_ALL_SPECS))
def test_a14_numeric_range_low_lt_high(spec: LogicalOpSpec):
    for col in spec.outputs:
        if col.range is not None:
            lo, hi = col.range
            assert lo < hi, (
                f"{spec.name}: column '{col.name}' has invalid range ({lo}, {hi}): low must be < high"
            )


# ---------------------------------------------------------------------------
# A-15: enum_by_param value lists must be non-empty
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("spec", _ALL_SPECS, ids=_spec_ids(_ALL_SPECS))
def test_a15_enum_by_param_values_nonempty(spec: LogicalOpSpec):
    """enum_by_param structure: {choice_value: [allowed_enum_values]}.
    Each value list must have at least one entry.
    """
    for col in spec.outputs:
        if col.enum_by_param is None:
            continue
        for choice_val, enum_vals in col.enum_by_param.items():
            assert len(enum_vals) >= 1, (
                f"{spec.name}: column '{col.name}' enum_by_param['{choice_val}'] "
                f"is empty"
            )
