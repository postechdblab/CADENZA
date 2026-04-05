"""
M10 expression extension tests.

Covers new MAP functions, FILTER functions, AGG types, and FLAT_MAP functions
added in M10.
"""
from __future__ import annotations

import pytest
import pandas as pd
import numpy as np

from cadenza.catalog.catalog import CadenzaCatalog
from cadenza.common.logical import (
    ExprCall,
    ExprLit,
    FilterNode,
    FlatMapEmitFn,
    FlatMapNode,
    MapNode,
    Measure,
    Plan,
    ReduceNode,
    ScanNode,
)
from cadenza.execution.engine import CadenzaEngine


@pytest.fixture
def engine() -> CadenzaEngine:
    return CadenzaEngine(catalog=CadenzaCatalog(), rm=None, strict=True)


def _plan(*nodes, output: str) -> Plan:
    return Plan(nodes=list(nodes), output=output)


def _run(engine, nodes, tables, output):
    plan = _plan(*nodes, output=output)
    return engine.execute(plan, tables).output


# ── MAP: to_str ───────────────────────────────────────────────────────────────

def test_map_to_str_numeric(engine):
    df = pd.DataFrame({"n": [1, 2, 3]})
    result = _run(engine, [
        ScanNode(id="s", table="t"),
        MapNode(id="m", input="s", adds={"s": ExprCall(fn="to_str", args=["n"])}),
    ], {"t": df}, "m")
    assert result["s"].tolist() == ["1", "2", "3"]


def test_map_to_str_nan_becomes_empty(engine):
    df = pd.DataFrame({"n": [1.0, None, 3.0]})
    result = _run(engine, [
        ScanNode(id="s", table="t"),
        MapNode(id="m", input="s", adds={"s": ExprCall(fn="to_str", args=["n"])}),
    ], {"t": df}, "m")
    assert result["s"].iloc[1] == ""


# ── MAP: if_else ──────────────────────────────────────────────────────────────

def test_map_if_else_literal_branches(engine):
    df = pd.DataFrame({"flag": [True, False, True]})
    result = _run(engine, [
        ScanNode(id="s", table="t"),
        MapNode(id="m", input="s", adds={
            "label": ExprCall(fn="if_else", args=["flag", {"lit": "yes"}, {"lit": "no"}])
        }),
    ], {"t": df}, "m")
    assert result["label"].tolist() == ["yes", "no", "yes"]


def test_map_if_else_column_branches(engine):
    df = pd.DataFrame({"cond": [True, False], "a": ["x", "x"], "b": ["y", "y"]})
    result = _run(engine, [
        ScanNode(id="s", table="t"),
        MapNode(id="m", input="s", adds={"out": ExprCall(fn="if_else", args=["cond", "a", "b"])}),
    ], {"t": df}, "m")
    assert result["out"].tolist() == ["x", "y"]


# ── MAP: round ────────────────────────────────────────────────────────────────

def test_map_round(engine):
    df = pd.DataFrame({"v": [1.2345, 2.6789]})
    result = _run(engine, [
        ScanNode(id="s", table="t"),
        MapNode(id="m", input="s", adds={"r": ExprCall(fn="round", args=["v", {"lit": 2}])}),
    ], {"t": df}, "m")
    assert result["r"].tolist() == [1.23, 2.68]


def test_map_round_zero_decimals(engine):
    df = pd.DataFrame({"v": [1.6, 2.4]})
    result = _run(engine, [
        ScanNode(id="s", table="t"),
        MapNode(id="m", input="s", adds={"r": ExprCall(fn="round", args=["v", {"lit": 0}])}),
    ], {"t": df}, "m")
    assert result["r"].tolist() == [2.0, 2.0]


# ── MAP: abs ──────────────────────────────────────────────────────────────────

def test_map_abs(engine):
    df = pd.DataFrame({"v": [-3.0, 1.5, -0.5]})
    result = _run(engine, [
        ScanNode(id="s", table="t"),
        MapNode(id="m", input="s", adds={"a": ExprCall(fn="abs", args=["v"])}),
    ], {"t": df}, "m")
    assert result["a"].tolist() == [3.0, 1.5, 0.5]


# ── MAP: slice ────────────────────────────────────────────────────────────────

def test_map_slice_prefix(engine):
    df = pd.DataFrame({"text": ["hello world", "foo bar"]})
    result = _run(engine, [
        ScanNode(id="s", table="t"),
        MapNode(id="m", input="s", adds={
            "prefix": ExprCall(fn="slice", args=["text", {"lit": 0}, {"lit": 5}])
        }),
    ], {"t": df}, "m")
    assert result["prefix"].tolist() == ["hello", "foo b"]


def test_map_slice_tail(engine):
    df = pd.DataFrame({"text": ["hello world"]})
    result = _run(engine, [
        ScanNode(id="s", table="t"),
        MapNode(id="m", input="s", adds={
            "tail": ExprCall(fn="slice", args=["text", {"lit": 6}, {"lit": 11}])
        }),
    ], {"t": df}, "m")
    assert result["tail"].tolist() == ["world"]


# ── FILTER: not_contains ──────────────────────────────────────────────────────

def test_filter_not_contains(engine):
    df = pd.DataFrame({"text": ["hello world", "foo bar", "hello foo"]})
    result = _run(engine, [
        ScanNode(id="s", table="t"),
        FilterNode(id="f", input="s", where={"fn": "not_contains", "args": [{"col": "text"}, "hello"]}),
    ], {"t": df}, "f")
    assert result["text"].tolist() == ["foo bar"]


# ── FILTER: not_isin ──────────────────────────────────────────────────────────

def test_filter_not_isin(engine):
    df = pd.DataFrame({"label": ["a", "b", "c", "a"]})
    result = _run(engine, [
        ScanNode(id="s", table="t"),
        FilterNode(id="f", input="s", where={"fn": "not_isin", "args": [{"col": "label"}, ["a", "b"]]}),
    ], {"t": df}, "f")
    assert result["label"].tolist() == ["c"]


# ── AGG: FIRST / LAST ─────────────────────────────────────────────────────────

def test_reduce_first(engine):
    df = pd.DataFrame({"cat": ["A", "A", "B"], "val": [10, 20, 30]})
    result = _run(engine, [
        ScanNode(id="s", table="t"),
        ReduceNode(id="r", input="s", group_by=["cat"],
                   measures=[Measure(agg="FIRST", input="val", output="first_val")]),
    ], {"t": df}, "r")
    a_row = result[result["cat"] == "A"]["first_val"].iloc[0]
    assert a_row == 10


def test_reduce_last(engine):
    df = pd.DataFrame({"cat": ["A", "A", "B"], "val": [10, 20, 30]})
    result = _run(engine, [
        ScanNode(id="s", table="t"),
        ReduceNode(id="r", input="s", group_by=["cat"],
                   measures=[Measure(agg="LAST", input="val", output="last_val")]),
    ], {"t": df}, "r")
    a_row = result[result["cat"] == "A"]["last_val"].iloc[0]
    assert a_row == 20


def test_reduce_first_global(engine):
    df = pd.DataFrame({"val": [5, 10, 15]})
    result = _run(engine, [
        ScanNode(id="s", table="t"),
        ReduceNode(id="r", input="s", group_by=[],
                   measures=[Measure(agg="FIRST", input="val", output="first_val")]),
    ], {"t": df}, "r")
    assert result["first_val"].iloc[0] == 5


# ── AGG: JOIN_STR ─────────────────────────────────────────────────────────────

def test_reduce_join_str_with_sep(engine):
    df = pd.DataFrame({"cat": ["A", "A", "B"], "text": ["foo", "bar", "baz"]})
    result = _run(engine, [
        ScanNode(id="s", table="t"),
        ReduceNode(id="r", input="s", group_by=["cat"],
                   measures=[Measure(agg="JOIN_STR", input="text", output="joined", sep=" | ")]),
    ], {"t": df}, "r")
    a_row = result[result["cat"] == "A"]["joined"].iloc[0]
    assert a_row == "foo | bar"


def test_reduce_join_str_nan_skipped(engine):
    df = pd.DataFrame({"cat": ["A", "A"], "text": ["hello", None]})
    result = _run(engine, [
        ScanNode(id="s", table="t"),
        ReduceNode(id="r", input="s", group_by=["cat"],
                   measures=[Measure(agg="JOIN_STR", input="text", output="joined", sep=" ")]),
    ], {"t": df}, "r")
    # NaN should become "" not "nan"
    assert "nan" not in result["joined"].iloc[0]


def test_reduce_join_str_global(engine):
    df = pd.DataFrame({"text": ["a", "b", "c"]})
    result = _run(engine, [
        ScanNode(id="s", table="t"),
        ReduceNode(id="r", input="s", group_by=[],
                   measures=[Measure(agg="JOIN_STR", input="text", output="joined", sep="-")]),
    ], {"t": df}, "r")
    assert result["joined"].iloc[0] == "a-b-c"


# ── FLAT_MAP: split_fixed ─────────────────────────────────────────────────────

def test_flat_map_split_fixed_basic(engine):
    df = pd.DataFrame({"text": ["abcdefgh"]})
    emit = FlatMapEmitFn(**{"fn": "split_fixed", "args": ["text", {"lit": 3}, {"lit": 0}], "as": "chunk"})
    result = _run(engine, [
        ScanNode(id="s", table="t"),
        FlatMapNode(id="fm", input="s", emit=emit),
    ], {"t": df}, "fm")
    assert result["chunk"].tolist() == ["abc", "def", "gh"]


def test_flat_map_split_fixed_with_overlap(engine):
    df = pd.DataFrame({"text": ["abcde"]})
    # chunk_size=3, overlap=1 → step=2 → ["abc", "cde", "e"]
    emit = FlatMapEmitFn(**{"fn": "split_fixed", "args": ["text", {"lit": 3}, {"lit": 1}], "as": "chunk"})
    result = _run(engine, [
        ScanNode(id="s", table="t"),
        FlatMapNode(id="fm", input="s", emit=emit),
    ], {"t": df}, "fm")
    chunks = result["chunk"].tolist()
    assert chunks[0] == "abc"
    assert chunks[1] == "cde"


def test_flat_map_split_fixed_expands_rows(engine):
    df = pd.DataFrame({"id": [1, 2], "text": ["abcdef", "xyz"]})
    emit = FlatMapEmitFn(**{"fn": "split_fixed", "args": ["text", {"lit": 3}, {"lit": 0}], "as": "chunk"})
    result = _run(engine, [
        ScanNode(id="s", table="t"),
        FlatMapNode(id="fm", input="s", emit=emit),
    ], {"t": df}, "fm")
    # row 1: ["abc","def"], row 2: ["xyz"] → 3 total rows
    assert len(result) == 3
    assert set(result["id"].tolist()) == {1, 2}
