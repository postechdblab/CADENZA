"""
Tests for v2 expression types: ExprCol, ExprTune, comparison/logical operators.

These are additive — existing eval_expr behavior (legacy string column refs) is unchanged.
"""
from __future__ import annotations

import pandas as pd
import pytest

from cadenza.common.logical import ExprCall, ExprCol, ExprLit, ExprTune, TuneSpec
from cadenza.execution.exprs import eval_expr


@pytest.fixture
def df():
    return pd.DataFrame({
        "score": [0.1, 0.5, 0.9],
        "label": ["CAT", "DOG", "CAT"],
        "text": ["hello", "world", "foo"],
        "flag": [True, False, True],
    })


# ── ExprCol ──────────────────────────────────────────────────────────────────

class TestExprCol:

    def test_column_reference(self, df):
        result = eval_expr(df, ExprCol(col="score"))
        assert list(result) == [0.1, 0.5, 0.9]

    def test_column_reference_from_dict(self, df):
        result = eval_expr(df, {"col": "label"})
        assert list(result) == ["CAT", "DOG", "CAT"]

    def test_missing_column_raises(self, df):
        with pytest.raises(KeyError, match="ghost"):
            eval_expr(df, ExprCol(col="ghost"))

    def test_string_is_literal_not_column(self, df):
        """Plain string 'score' is literal, NOT column reference."""
        # Even though 'score' column exists, plain string is literal
        result = eval_expr(df, ExprLit(lit="score"))
        assert list(result) == ["score", "score", "score"]

    def test_col_ref_in_fn_args(self, df):
        """{"col": "X"} works inside ExprCall args."""
        result = eval_expr(df, {"fn": "lower", "args": [{"col": "label"}]})
        assert list(result) == ["cat", "dog", "cat"]


# ── ExprTune ─────────────────────────────────────────────────────────────────

class TestExprTune:

    def test_tune_ref_with_float(self, df):
        result = eval_expr(df, ExprTune(tune="t"), tune={"t": 0.5})
        assert list(result) == [0.5, 0.5, 0.5]

    def test_tune_ref_with_tunespec(self, df):
        spec = TuneSpec(default=0.3, range=(0.0, 1.0), value=0.7)
        result = eval_expr(df, {"tune": "t"}, tune={"t": spec})
        assert list(result) == [0.7, 0.7, 0.7]

    def test_tune_ref_uses_default_when_no_value(self, df):
        spec = TuneSpec(default=0.3, range=(0.0, 1.0))
        result = eval_expr(df, {"tune": "t"}, tune={"t": spec})
        assert list(result) == [0.3, 0.3, 0.3]

    def test_tune_ref_missing_raises(self, df):
        with pytest.raises(KeyError, match="t"):
            eval_expr(df, ExprTune(tune="t"), tune={})

    def test_tune_ref_no_tune_dict_raises(self, df):
        with pytest.raises(KeyError, match="t"):
            eval_expr(df, ExprTune(tune="t"))


# ── Comparison operators ─────────────────────────────────────────────────────

class TestComparisonOps:

    def test_gt(self, df):
        result = eval_expr(df, {"fn": "gt", "args": [{"col": "score"}, 0.5]})
        assert list(result) == [False, False, True]

    def test_ge(self, df):
        result = eval_expr(df, {"fn": "ge", "args": [{"col": "score"}, 0.5]})
        assert list(result) == [False, True, True]

    def test_lt(self, df):
        result = eval_expr(df, {"fn": "lt", "args": [{"col": "score"}, 0.5]})
        assert list(result) == [True, False, False]

    def test_le(self, df):
        result = eval_expr(df, {"fn": "le", "args": [{"col": "score"}, 0.5]})
        assert list(result) == [True, True, False]

    def test_eq(self, df):
        result = eval_expr(df, {"fn": "eq", "args": [{"col": "label"}, "CAT"]})
        assert list(result) == [True, False, True]

    def test_ne(self, df):
        result = eval_expr(df, {"fn": "ne", "args": [{"col": "label"}, "CAT"]})
        assert list(result) == [False, True, False]

    def test_gt_with_tune(self, df):
        result = eval_expr(
            df,
            {"fn": "gt", "args": [{"col": "score"}, {"tune": "t"}]},
            tune={"t": 0.5},
        )
        assert list(result) == [False, False, True]


# ── Logical operators ────────────────────────────────────────────────────────

class TestLogicalOps:

    def test_and(self, df):
        expr = {"fn": "and", "args": [
            {"fn": "eq", "args": [{"col": "label"}, "CAT"]},
            {"fn": "gt", "args": [{"col": "score"}, 0.5]},
        ]}
        result = eval_expr(df, expr)
        assert list(result) == [False, False, True]

    def test_or(self, df):
        expr = {"fn": "or", "args": [
            {"fn": "eq", "args": [{"col": "label"}, "DOG"]},
            {"fn": "gt", "args": [{"col": "score"}, 0.5]},
        ]}
        result = eval_expr(df, expr)
        assert list(result) == [False, True, True]

    def test_not(self, df):
        result = eval_expr(df, {"fn": "not", "args": [{"col": "flag"}]})
        assert list(result) == [False, True, False]

    def test_complex_predicate(self, df):
        """(label == 'CAT') and (score > ${t})"""
        expr = {"fn": "and", "args": [
            {"fn": "eq", "args": [{"col": "label"}, "CAT"]},
            {"fn": "gt", "args": [{"col": "score"}, {"tune": "t"}]},
        ]}
        result = eval_expr(df, expr, tune={"t": 0.5})
        # CAT and score>0.5: only row 2 (score=0.9, label=CAT)
        assert list(result) == [False, False, True]


# ── Filter-style functions ───────────────────────────────────────────────────

class TestFilterFunctions:

    def test_icontains(self, df):
        result = eval_expr(df, {"fn": "icontains", "args": [{"col": "text"}, "HELLO"]})
        assert list(result) == [True, False, False]

    def test_not_contains(self, df):
        result = eval_expr(df, {"fn": "not_contains", "args": [{"col": "text"}, "z"]})
        assert list(result) == [True, True, True]
        result2 = eval_expr(df, {"fn": "not_contains", "args": [{"col": "text"}, "oo"]})
        assert list(result2) == [True, True, False]

    def test_startswith(self, df):
        result = eval_expr(df, {"fn": "startswith", "args": [{"col": "text"}, "he"]})
        assert list(result) == [True, False, False]

    def test_endswith(self, df):
        result = eval_expr(df, {"fn": "endswith", "args": [{"col": "text"}, "oo"]})
        assert list(result) == [False, False, True]

    def test_is_null(self):
        df = pd.DataFrame({"x": [1, None, 3]})
        result = eval_expr(df, {"fn": "is_null", "args": [{"col": "x"}]})
        assert list(result) == [False, True, False]

    def test_not_null(self):
        df = pd.DataFrame({"x": [1, None, 3]})
        result = eval_expr(df, {"fn": "not_null", "args": [{"col": "x"}]})
        assert list(result) == [True, False, True]

    def test_isin(self, df):
        result = eval_expr(df, {"fn": "isin", "args": [{"col": "label"}, ["CAT", "BIRD"]]})
        assert list(result) == [True, False, True]

    def test_not_isin(self, df):
        result = eval_expr(df, {"fn": "not_isin", "args": [{"col": "label"}, ["CAT"]]})
        assert list(result) == [False, True, False]


# ── List literal ─────────────────────────────────────────────────────────────

class TestListLiteral:

    def test_list_broadcast(self, df):
        result = eval_expr(df, ["CAT", "DOG"])
        assert all(v == ["CAT", "DOG"] for v in result)
        assert len(result) == len(df)


# ── FILTER with expression tree ──────────────────────────────────────────────

class TestFilterExprTree:

    def test_simple_gt(self):
        from cadenza.execution.exprs import _apply_filter
        df = pd.DataFrame({"score": [0.1, 0.5, 0.9], "id": [1, 2, 3]})
        result = _apply_filter(
            df,
            {"fn": "gt", "args": [{"col": "score"}, 0.5]},
            tune={},
        )
        assert list(result["id"]) == [3]

    def test_eq_string(self):
        from cadenza.execution.exprs import _apply_filter
        df = pd.DataFrame({"label": ["CAT", "DOG", "CAT"], "id": [1, 2, 3]})
        result = _apply_filter(
            df,
            {"fn": "eq", "args": [{"col": "label"}, "CAT"]},
            tune={},
        )
        assert list(result["id"]) == [1, 3]

    def test_and_predicate(self):
        from cadenza.execution.exprs import _apply_filter
        df = pd.DataFrame({"score": [0.1, 0.5, 0.9], "label": ["CAT", "DOG", "CAT"]})
        result = _apply_filter(
            df,
            {"fn": "and", "args": [
                {"fn": "eq", "args": [{"col": "label"}, "CAT"]},
                {"fn": "gt", "args": [{"col": "score"}, 0.5]},
            ]},
            tune={},
        )
        assert len(result) == 1
        assert result["score"].iloc[0] == 0.9

    def test_with_tune_ref(self):
        from cadenza.execution.exprs import _apply_filter
        from cadenza.common.logical import TuneSpec
        df = pd.DataFrame({"score": [0.1, 0.5, 0.9]})
        result = _apply_filter(
            df,
            {"fn": "gt", "args": [{"col": "score"}, {"tune": "t"}]},
            tune={"t": TuneSpec(default=0.3, range=(0.0, 1.0), value=0.4)},
        )
        # score > 0.4 → [0.5, 0.9]
        assert len(result) == 2

    def test_contains_predicate(self):
        from cadenza.execution.exprs import _apply_filter
        df = pd.DataFrame({"text": ["hello world", "foo bar", "hello foo"]})
        result = _apply_filter(
            df,
            {"fn": "contains", "args": [{"col": "text"}, "hello"]},
            tune={},
        )
        assert len(result) == 2

    def test_isin_predicate(self):
        from cadenza.execution.exprs import _apply_filter
        df = pd.DataFrame({"label": ["CAT", "DOG", "BIRD", "CAT"]})
        result = _apply_filter(
            df,
            {"fn": "isin", "args": [{"col": "label"}, ["CAT", "BIRD"]]},
            tune={},
        )
        assert len(result) == 3

    def test_legacy_string_still_works(self):
        from cadenza.execution.exprs import _apply_filter
        df = pd.DataFrame({"score": [0.1, 0.5, 0.9]})
        result = _apply_filter(df, "score > 0.5", tune={})
        assert len(result) == 1
