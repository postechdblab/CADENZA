"""
Tests for execution/validate.py — per-node validation functions.
"""
from __future__ import annotations

import pytest

from cadenza.execution.validate import (
    SUPPORTED_AGG_TYPES,
    SUPPORTED_FILTER_FNS,
    SUPPORTED_FLAT_MAP_FNS,
    SUPPORTED_MAP_FNS,
    validate_agg_type,
    validate_filter_predicate,
    validate_flat_map_emit_fn,
    validate_map_fn,
)


# ── validate_filter_predicate ─────────────────────────────────────────────────

class TestValidateFilterPredicate:

    def test_simple_arithmetic_is_valid(self):
        assert validate_filter_predicate("score > 0.5", set()) == []

    def test_compound_arithmetic_is_valid(self):
        assert validate_filter_predicate("score >= 0.3 and score <= 0.9", set()) == []

    def test_tunable_substitution_valid(self):
        assert validate_filter_predicate("score > ${t}", {"t"}) == []

    def test_tunable_missing_key_error(self):
        errs = validate_filter_predicate("score > ${threshold}", set())
        assert len(errs) == 1
        assert "threshold" in errs[0]

    def test_tunable_multiple_keys_one_missing(self):
        errs = validate_filter_predicate("a > ${x} and b < ${y}", {"x"})
        assert len(errs) == 1
        assert "y" in errs[0]

    def test_single_fn_contains_valid(self):
        assert validate_filter_predicate("contains(text, 'spam')", set()) == []

    def test_single_fn_is_null_valid(self):
        assert validate_filter_predicate("is_null(email)", set()) == []

    def test_single_fn_isin_valid(self):
        assert validate_filter_predicate("isin(label, ['a','b'])", set()) == []

    def test_single_fn_startswith_valid(self):
        assert validate_filter_predicate("startswith(col, 'pre')", set()) == []

    def test_single_fn_unsupported_raises(self):
        errs = validate_filter_predicate("unknown_fn(col, 'x')", set())
        assert len(errs) == 1
        assert "unknown_fn" in errs[0]

    def test_compound_fn_and_arithmetic_invalid(self):
        errs = validate_filter_predicate("contains(text, 'spam') and score > 0.5", set())
        assert len(errs) == 1
        assert "AND/OR" in errs[0] or "and" in errs[0].lower()

    def test_compound_two_fns_or_invalid(self):
        errs = validate_filter_predicate("is_null(a) or is_null(b)", set())
        assert len(errs) == 1

    def test_all_supported_filter_fns_pass(self):
        for fn in SUPPORTED_FILTER_FNS:
            errs = validate_filter_predicate(f"{fn}(col, 'arg')", set())
            assert errs == [], f"{fn!r} should be valid but got: {errs}"

    def test_empty_string_no_crash(self):
        # Empty string: falls through to arithmetic path (pandas eval will fail
        # at execution time, but validation itself should not raise)
        errs = validate_filter_predicate("", set())
        assert isinstance(errs, list)


# ── validate_map_fn ───────────────────────────────────────────────────────────

class TestValidateMapFn:

    def test_all_supported_fns_valid(self):
        for fn in SUPPORTED_MAP_FNS:
            assert validate_map_fn(fn) == [], f"{fn!r} should be valid"

    def test_unsupported_fn_returns_error(self):
        errs = validate_map_fn("unknown_fn")
        assert len(errs) == 1
        assert "unknown_fn" in errs[0]

    def test_arithmetic_expression_not_valid(self):
        # Arithmetic is not a function name — reported as unsupported
        errs = validate_map_fn("add")
        assert len(errs) == 1

    def test_empty_string_not_valid(self):
        errs = validate_map_fn("")
        assert len(errs) == 1


# ── validate_flat_map_emit_fn ─────────────────────────────────────────────────

class TestValidateFlatMapEmitFn:

    def test_split_regex_valid(self):
        assert validate_flat_map_emit_fn("split_regex") == []

    def test_all_supported_fns_valid(self):
        for fn in SUPPORTED_FLAT_MAP_FNS:
            assert validate_flat_map_emit_fn(fn) == [], f"{fn!r} should be valid"

    def test_unsupported_fn_error(self):
        errs = validate_flat_map_emit_fn("tokenize")
        assert len(errs) == 1
        assert "tokenize" in errs[0]


# ── validate_agg_type ─────────────────────────────────────────────────────────

class TestValidateAggType:

    def test_all_supported_aggs_valid(self):
        for agg in SUPPORTED_AGG_TYPES:
            assert validate_agg_type(agg) == [], f"{agg!r} should be valid"

    def test_median_not_supported(self):
        errs = validate_agg_type("MEDIAN")
        assert len(errs) == 1
        assert "MEDIAN" in errs[0]

    def test_lowercase_agg_not_supported(self):
        # Engine expects uppercase — lowercase should fail
        errs = validate_agg_type("count")
        assert len(errs) == 1

    def test_empty_agg_not_supported(self):
        errs = validate_agg_type("")
        assert len(errs) == 1
