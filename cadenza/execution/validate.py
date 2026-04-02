"""
execution/validate.py
──────────────────────────────────
Per-node validation functions — check node configuration without executing it.

SUPPORTED_* frozensets are imported from exprs.py (the single source of truth).
When exprs.py adds or removes a function, validation automatically reflects it.

Exported:
    validate_filter_predicate(where, tune_keys) -> List[str]
    validate_map_fn(fn) -> List[str]
    validate_flat_map_emit_fn(fn) -> List[str]
    validate_agg_type(agg) -> List[str]
"""
from __future__ import annotations

import re
from typing import List, Set

from cadenza.execution.exprs import (
    SUPPORTED_AGG_TYPES,
    SUPPORTED_FILTER_FNS,
    SUPPORTED_FLAT_MAP_FNS,
    SUPPORTED_MAP_FNS,
)

# ── Internal patterns (mirror exprs.py) ───────────────────────────────────────

_TUNABLE_RE = re.compile(r"\$\{(\w+)\}")
# Matches the WHOLE predicate string as one top-level function call: fn(...)
_WHERE_FN_RE = re.compile(r"^(\w+)\s*\((.+)\)$", re.DOTALL)


# ── Validation functions ───────────────────────────────────────────────────────

def validate_filter_predicate(where: str, tune_keys: Set[str]) -> List[str]:
    """
    Validate a FILTER 'where' predicate string.

    Checks:
      1. All ${var} references exist in tune_keys.
      2. If the predicate has AND/OR AND a function call → unsupported compound.
      3. If the predicate is a single function call, the function is supported.

    Returns a list of error strings. Empty list = valid.
    """
    errors: List[str] = []

    # Expression tree: skip legacy string validation
    if not isinstance(where, str):
        return errors

    # 1. Check tunable references
    for key in _TUNABLE_RE.findall(where):
        if key not in tune_keys:
            errors.append(
                f"Undefined tunable ${{'{key}'}} — not found in tune dict "
                f"(available: {sorted(tune_keys) or 'none'})"
            )

    # Substitute tunables with a placeholder for structural analysis
    where_sub = _TUNABLE_RE.sub("0", where).strip()

    # 2. Check for unsupported compound: AND/OR present alongside a function call.
    #    Pure arithmetic AND/OR (no function calls) is fine — pandas eval handles it.
    has_and_or = bool(re.search(r"\b(and|or)\b", where_sub, re.IGNORECASE))
    fn_calls = [f for f in re.findall(r"\b(\w+)\s*\(", where_sub)
                if f in SUPPORTED_FILTER_FNS]
    if has_and_or and fn_calls:
        errors.append(
            f"FILTER predicate mixes function call(s) {fn_calls} with AND/OR "
            f"logic. This is UNSUPPORTED. "
            f"Fix: split into two FILTER nodes, or precompute a boolean column "
            f"in a MAP node and filter on that."
        )
        return errors

    # 3. Check for a single top-level function call — validate the function name.
    m = _WHERE_FN_RE.match(where_sub)
    if m:
        fn = m.group(1)
        if fn not in SUPPORTED_FILTER_FNS:
            errors.append(
                f"Unsupported FILTER function {fn!r}. "
                f"Supported: {sorted(SUPPORTED_FILTER_FNS)}"
            )

    return errors


def validate_map_fn(fn: str) -> List[str]:
    """
    Validate one ExprCall function name used in a MAP 'adds' expression.

    Returns a list of error strings. Empty list = valid.
    """
    if fn not in SUPPORTED_MAP_FNS:
        return [
            f"Unsupported MAP ExprCall function {fn!r}. "
            f"Supported: {sorted(SUPPORTED_MAP_FNS)}"
        ]
    return []


def validate_flat_map_emit_fn(fn: str) -> List[str]:
    """
    Validate a FlatMapEmitFn 'fn' field.

    Returns a list of error strings. Empty list = valid.
    """
    if fn not in SUPPORTED_FLAT_MAP_FNS:
        return [
            f"Unsupported FLAT_MAP emit fn {fn!r}. "
            f"Supported: {sorted(SUPPORTED_FLAT_MAP_FNS)}"
        ]
    return []


def validate_agg_type(agg: str) -> List[str]:
    """
    Validate one REDUCE aggregation type string.

    Returns a list of error strings. Empty list = valid.
    """
    if agg not in SUPPORTED_AGG_TYPES:
        return [
            f"Unsupported REDUCE agg type {agg!r}. "
            f"Supported: {sorted(SUPPORTED_AGG_TYPES)}"
        ]
    return []
