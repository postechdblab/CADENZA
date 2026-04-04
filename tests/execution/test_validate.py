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

    def test_simple_comparison_valid(self):
        where = {"fn": "gt", "args": [{"col": "score"}, 0.5]}
        assert validate_filter_predicate(where, set()) == []

    def test_compound_and_valid(self):
        where = {"fn": "and", "args": [
            {"fn": "ge", "args": [{"col": "score"}, 0.3]},
            {"fn": "le", "args": [{"col": "score"}, 0.9]},
        ]}
        assert validate_filter_predicate(where, set()) == []

    def test_tune_ref_valid(self):
        where = {"fn": "gt", "args": [{"col": "score"}, {"tune": "t"}]}
        assert validate_filter_predicate(where, {"t"}) == []

    def test_tune_missing_key_error(self):
        where = {"fn": "gt", "args": [{"col": "score"}, {"tune": "threshold"}]}
        errs = validate_filter_predicate(where, set())
        assert len(errs) == 1
        assert "threshold" in errs[0]

    def test_contains_valid(self):
        where = {"fn": "contains", "args": [{"col": "text"}, "spam"]}
        assert validate_filter_predicate(where, set()) == []

    def test_is_null_valid(self):
        where = {"fn": "is_null", "args": [{"col": "email"}]}
        assert validate_filter_predicate(where, set()) == []

    def test_isin_valid(self):
        where = {"fn": "isin", "args": [{"col": "label"}, ["a", "b"]]}
        assert validate_filter_predicate(where, set()) == []

    def test_unsupported_fn_error(self):
        where = {"fn": "unknown_fn", "args": [{"col": "col"}]}
        errs = validate_filter_predicate(where, set())
        assert len(errs) == 1
        assert "unknown_fn" in errs[0]

    def test_all_supported_filter_fns_pass(self):
        for fn in SUPPORTED_FILTER_FNS:
            where = {"fn": fn, "args": [{"col": "col"}, "arg"]}
            errs = validate_filter_predicate(where, set())
            assert errs == [], f"{fn!r} should be valid but got: {errs}"

    def test_non_dict_returns_empty(self):
        assert validate_filter_predicate(None, set()) == []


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
