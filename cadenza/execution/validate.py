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

from typing import Any, List, Set

from cadenza.execution.exprs import (
    SUPPORTED_AGG_TYPES,
    SUPPORTED_FILTER_FNS,
    SUPPORTED_FLAT_MAP_FNS,
    SUPPORTED_MAP_FNS,
)


# ── Validation functions ───────────────────────────────────────────────────────

def validate_filter_predicate(where: Any, tune_keys: Set[str]) -> List[str]:
    """
    Validate a FILTER 'where' expression tree.

    Returns a list of error strings. Empty list = valid.
    """
    errors: List[str] = []

    # Expression trees are validated at execution time by eval_expr.
    # Static validation catches unsupported function names.
    fns = _extract_expr_fns(where)
    supported = SUPPORTED_FILTER_FNS | {"eq", "ne", "gt", "ge", "lt", "le", "and", "or", "not"}
    for fn in fns:
        if fn not in supported:
            errors.append(
                f"Unsupported FILTER function {fn!r}. "
                f"Supported: {sorted(supported)}"
            )

    # Check tune references
    tune_refs = _extract_tune_refs(where)
    for key in tune_refs:
        if key not in tune_keys:
            errors.append(
                f"Undefined tunable {key!r} — not found in tune dict "
                f"(available: {sorted(tune_keys) or 'none'})"
            )

    return errors


def _extract_expr_fns(expr: Any) -> Set[str]:
    """Extract all function names from an expression tree."""
    fns: Set[str] = set()
    if isinstance(expr, dict):
        if "fn" in expr:
            fns.add(expr["fn"])
            for arg in expr.get("args", []):
                fns |= _extract_expr_fns(arg)
    return fns


def _extract_tune_refs(expr: Any) -> Set[str]:
    """Extract all tune variable references from an expression tree."""
    refs: Set[str] = set()
    if isinstance(expr, dict):
        if "tune" in expr and len(expr) == 1:
            refs.add(expr["tune"])
        if "fn" in expr:
            for arg in expr.get("args", []):
                refs |= _extract_tune_refs(arg)
    return refs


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
