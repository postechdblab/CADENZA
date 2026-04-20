"""
M9 inline node tests — T1–T23.

All tests use CadenzaEngine with an empty catalog (no CATALOG nodes).
"""
from __future__ import annotations

import pytest
import pandas as pd

from cadenza.catalog.catalog import CadenzaCatalog
from cadenza.common.logical import (
    AntiJoinNode,
    DistinctNode,
    ExprCall,
    ExprLit,
    FilterNode,
    FlatMapEmitFrom,
    FlatMapEmitFn,
    FlatMapNode,
    JoinNode,
    JoinOn,
    LimitNode,
    MapNode,
    Measure,
    Plan,
    ProjectNode,
    ReduceNode,
    ScanNode,
    SemiJoinNode,
    SortBy,
    SortNode,
    TopKNode,
    TuneSpec,
    UnionNode,
)
from cadenza.execution.engine import CadenzaEngine
from cadenza.execution.result import ExecutionError


@pytest.fixture
def engine() -> CadenzaEngine:
    return CadenzaEngine(catalog=CadenzaCatalog(), rm=None, strict=True)


@pytest.fixture
def lenient_engine() -> CadenzaEngine:
    return CadenzaEngine(catalog=CadenzaCatalog(), rm=None, strict=False)


def _plan(*nodes, output: str) -> Plan:
    return Plan(nodes=list(nodes), output=output)


# ── T1: SCAN ──────────────────────────────────────────────────────────────────

def test_scan_single_table(engine, tiny_tables, tiny_df):
    from cadenza.common.constants import TRACK_ID_COL
    plan = _plan(ScanNode(id="n0", table="docs"), output="n0")
    result = engine.execute(plan, tiny_tables)
    # SCAN injects _cadenza_track_id; compare only original columns
    out = result.output.drop(columns=[TRACK_ID_COL], errors="ignore").reset_index(drop=True)
    pd.testing.assert_frame_equal(out, tiny_df)


def test_scan_does_not_mutate_original(engine, tiny_tables, tiny_df):
    plan = _plan(ScanNode(id="n0", table="docs"), output="n0")
    result = engine.execute(plan, tiny_tables)
    result.output["MUTATED"] = 1
    assert "MUTATED" not in tiny_tables["docs"].columns


# ── T2: SCAN missing table ─────────────────────────────────────────────────────

def test_scan_missing_table_raises(engine):
    plan = _plan(ScanNode(id="n0", table="ghost"), output="n0")
    with pytest.raises((KeyError, ExecutionError)):
        engine.execute(plan, {})


# ── T3: PROJECT ───────────────────────────────────────────────────────────────

def test_project_keep_and_rename(engine, tiny_tables):
    from cadenza.common.constants import TRACK_ID_COL
    plan = _plan(
        ScanNode(id="n0", table="docs"),
        ProjectNode(id="n1", input="n0", keep=["id", "text"], rename={"id": "doc_id"}),
        output="n1",
    )
    result = engine.execute(plan, tiny_tables)
    # PROJECT auto-preserves TRACK_ID_COL (system column, invisible to logical plan)
    assert "doc_id" in result.output.columns
    assert "text" in result.output.columns
    assert TRACK_ID_COL in result.output.columns
    assert list(result.output["doc_id"]) == [1, 2, 3]


# ── T4: FILTER simple where ───────────────────────────────────────────────────

def test_filter_simple_where(engine, tiny_tables):
    plan = _plan(
        ScanNode(id="n0", table="docs"),
        FilterNode(id="n1", input="n0",
                   where={"fn": "gt", "args": [{"col": "score"}, 0.5]}),
        output="n1",
    )
    result = engine.execute(plan, tiny_tables)
    assert list(result.output["score"]) == [0.7, 0.9]


# ── T5: FILTER tunable where ──────────────────────────────────────────────────

def test_filter_tunable_where(engine, tiny_tables):
    plan = _plan(
        ScanNode(id="n0", table="docs"),
        FilterNode(
            id="n1",
            input="n0",
            where={"fn": "gt", "args": [{"col": "score"}, {"tune": "t"}]},
            tune={"t": TuneSpec(default=0.5, range=(0.0, 1.0), value=0.7)},
        ),
        output="n1",
    )
    result = engine.execute(plan, tiny_tables)
    assert list(result.output["score"]) == [0.9]


# ── T6: FILTER strict raises ──────────────────────────────────────────────────

def test_filter_strict_raises(engine, tiny_tables):
    # regex_match with invalid regex pattern causes runtime error
    plan = _plan(
        ScanNode(id="n0", table="docs"),
        FilterNode(id="n1", input="n0",
                   where={"fn": "regex_match", "args": [{"col": "text"}, "[invalid"]}),
        output="n1",
    )
    with pytest.raises(ExecutionError):
        engine.execute(plan, tiny_tables)


# ── T7: FILTER lenient returns empty ──────────────────────────────────────────

def test_filter_lenient_returns_empty(lenient_engine, tiny_tables):
    plan = _plan(
        ScanNode(id="n0", table="docs"),
        FilterNode(id="n1", input="n0",
                   where={"fn": "regex_match", "args": [{"col": "text"}, "[invalid"]}),
        output="n1",
    )
    result = lenient_engine.execute(plan, tiny_tables)
    assert len(result.output) == 0


# ── T8: MAP concat ────────────────────────────────────────────────────────────

def test_map_expr_concat(engine):
    df = pd.DataFrame({"first": ["Hello", "Foo"], "last": ["World", "Bar"]})
    plan = _plan(
        ScanNode(id="n0", table="t"),
        MapNode(
            id="n1",
            input="n0",
            adds={"full": ExprCall(fn="concat", args=["first", "last"], sep=" ")},
        ),
        output="n1",
    )
    result = engine.execute(plan, {"t": df})
    assert list(result.output["full"]) == ["Hello World", "Foo Bar"]


# ── T9: MAP lower / upper ─────────────────────────────────────────────────────

def test_map_expr_lower_upper(engine, tiny_tables):
    plan = _plan(
        ScanNode(id="n0", table="docs"),
        MapNode(
            id="n1",
            input="n0",
            adds={
                "lower_text": ExprCall(fn="lower", args=["text"]),
                "upper_text": ExprCall(fn="upper", args=["text"]),
            },
        ),
        output="n1",
    )
    result = engine.execute(plan, tiny_tables)
    assert result.output["lower_text"].iloc[0] == "hello world"
    assert result.output["upper_text"].iloc[0] == "HELLO WORLD"


# ── T10: FLAT_MAP from list column ────────────────────────────────────────────

def test_flat_map_from_list_col(engine):
    df = pd.DataFrame({"id": [1, 2], "items": [["a", "b"], ["c"]]})
    emit = FlatMapEmitFrom(**{"as": "item", "from": "items"})
    plan = _plan(
        ScanNode(id="n0", table="t"),
        FlatMapNode(id="n1", input="n0", emit=emit),
        output="n1",
    )
    result = engine.execute(plan, {"t": df})
    assert len(result.output) == 3  # a, b, c
    assert list(result.output["item"]) == ["a", "b", "c"]


# ── T11: FLAT_MAP fn split_regex ──────────────────────────────────────────────

def test_flat_map_fn_split_regex(engine, tiny_tables):
    emit = FlatMapEmitFn(**{"as": "token", "fn": "split_regex", "args": ["text", {"lit": r"\s+"}]})
    plan = _plan(
        ScanNode(id="n0", table="docs"),
        FlatMapNode(id="n1", input="n0", emit=emit),
        output="n1",
    )
    result = engine.execute(plan, tiny_tables)
    # "Hello world" → 2, "foo bar" → 2, "baz" → 1 = 5 rows
    assert len(result.output) == 5
    assert "token" in result.output.columns


# ── T12: JOIN inner ───────────────────────────────────────────────────────────

def test_join_inner(engine):
    left = pd.DataFrame({"id": [1, 2, 3], "val": ["a", "b", "c"]})
    right = pd.DataFrame({"id": [2, 3, 4], "info": ["x", "y", "z"]})
    on = [JoinOn(left="id", right="id")]
    plan = _plan(
        ScanNode(id="l", table="left"),
        ScanNode(id="r", table="right"),
        JoinNode(id="j", left="l", right="r", on=on),
        output="j",
    )
    result = engine.execute(plan, {"left": left, "right": right})
    assert set(result.output["id"]) == {2, 3}
    assert "val" in result.output.columns
    assert "info" in result.output.columns


# ── T13: JOIN left ────────────────────────────────────────────────────────────

def test_join_left(engine):
    left = pd.DataFrame({"id": [1, 2], "val": ["a", "b"]})
    right = pd.DataFrame({"id": [2], "info": ["x"]})
    on = [JoinOn(left="id", right="id")]
    plan = _plan(
        ScanNode(id="l", table="left"),
        ScanNode(id="r", table="right"),
        JoinNode(id="j", left="l", right="r", on=on, how="LEFT"),
        output="j",
    )
    result = engine.execute(plan, {"left": left, "right": right})
    assert len(result.output) == 2  # both left rows preserved
    assert result.output["info"].isna().sum() == 1


# ── T14: SEMI_JOIN correct rows ───────────────────────────────────────────────

def test_semi_join_correct_rows(engine):
    left = pd.DataFrame({"id": [1, 2, 3], "val": ["a", "b", "c"]})
    right = pd.DataFrame({"id": [2, 3, 5], "extra": ["x", "y", "z"]})
    on = [JoinOn(left="id", right="id")]
    plan = _plan(
        ScanNode(id="l", table="left"),
        ScanNode(id="r", table="right"),
        SemiJoinNode(id="sj", left="l", right="r", on=on),
        output="sj",
    )
    result = engine.execute(plan, {"left": left, "right": right})
    assert list(result.output["id"]) == [2, 3]
    assert list(result.output["val"]) == ["b", "c"]


# ── T15: ANTI_JOIN correct rows ───────────────────────────────────────────────

def test_anti_join_correct_rows(engine):
    left = pd.DataFrame({"id": [1, 2, 3], "val": ["a", "b", "c"]})
    right = pd.DataFrame({"id": [2, 3, 5]})
    on = [JoinOn(left="id", right="id")]
    plan = _plan(
        ScanNode(id="l", table="left"),
        ScanNode(id="r", table="right"),
        AntiJoinNode(id="aj", left="l", right="r", on=on),
        output="aj",
    )
    result = engine.execute(plan, {"left": left, "right": right})
    assert list(result.output["id"]) == [1]


# ── T16: SEMI_JOIN no column pollution ────────────────────────────────────────

def test_semi_join_no_column_pollution(engine):
    left = pd.DataFrame({"id": [1, 2], "val": ["a", "b"]})
    right = pd.DataFrame({"id": [2], "extra": ["x"], "other": [99]})
    on = [JoinOn(left="id", right="id")]
    plan = _plan(
        ScanNode(id="l", table="left"),
        ScanNode(id="r", table="right"),
        SemiJoinNode(id="sj", left="l", right="r", on=on),
        output="sj",
    )
    result = engine.execute(plan, {"left": left, "right": right})
    # _cadenza_track_id is injected by SCAN — other extra columns must not appear
    assert {"id", "val"}.issubset(result.output.columns)
    assert "_merge" not in result.output.columns
    assert "extra" not in result.output.columns


# ── T17: ANTI_JOIN no column pollution ────────────────────────────────────────

def test_anti_join_no_column_pollution(engine):
    left = pd.DataFrame({"id": [1, 2], "val": ["a", "b"]})
    right = pd.DataFrame({"id": [2], "extra": ["x"]})
    on = [JoinOn(left="id", right="id")]
    plan = _plan(
        ScanNode(id="l", table="left"),
        ScanNode(id="r", table="right"),
        AntiJoinNode(id="aj", left="l", right="r", on=on),
        output="aj",
    )
    result = engine.execute(plan, {"left": left, "right": right})
    # _cadenza_track_id is injected by SCAN — other extra columns must not appear
    assert {"id", "val"}.issubset(result.output.columns)
    assert "_merge" not in result.output.columns


# ── T18: REDUCE count and sum ─────────────────────────────────────────────────

def test_reduce_count_and_sum(engine, cat_df):
    plan = _plan(
        ScanNode(id="n0", table="cats"),
        ReduceNode(
            id="n1",
            input="n0",
            group_by=["cat"],
            measures=[
                Measure(agg="COUNT", input="text", output="cnt"),
                Measure(agg="SUM", input="score", output="total"),
            ],
        ),
        output="n1",
    )
    result = engine.execute(plan, {"cats": cat_df})
    df = result.output.sort_values("cat").reset_index(drop=True)
    assert list(df["cat"]) == ["A", "B"]
    assert list(df["cnt"]) == [2, 1]
    assert abs(df["total"].iloc[0] - 1.0) < 1e-9  # 0.3+0.7
    assert abs(df["total"].iloc[1] - 0.9) < 1e-9


# ── T19: REDUCE pick_best ─────────────────────────────────────────────────────

def test_reduce_pick_best(engine, cat_df):
    plan = _plan(
        ScanNode(id="n0", table="cats"),
        ReduceNode(
            id="n1",
            input="n0",
            group_by=["cat"],
            measures=[
                Measure(agg="PICK_BEST", score="score", take=["text"], output_prefix="best_"),
            ],
        ),
        output="n1",
    )
    result = engine.execute(plan, {"cats": cat_df})
    df = result.output.sort_values("cat").reset_index(drop=True)
    assert list(df["cat"]) == ["A", "B"]
    assert df.loc[df["cat"] == "A", "best_text"].iloc[0] == "foo bar"   # max score 0.7
    assert df.loc[df["cat"] == "B", "best_text"].iloc[0] == "baz"       # max score 0.9


# ── T20: DISTINCT ─────────────────────────────────────────────────────────────

def test_distinct_subset(engine):
    df = pd.DataFrame({"cat": ["A", "A", "B"], "val": [1, 2, 3]})
    plan = _plan(
        ScanNode(id="n0", table="t"),
        DistinctNode(id="n1", input="n0", subset=["cat"]),
        output="n1",
    )
    result = engine.execute(plan, {"t": df})
    assert len(result.output) == 2
    assert set(result.output["cat"]) == {"A", "B"}


# ── T21: SORT desc ────────────────────────────────────────────────────────────

def test_sort_desc(engine, tiny_tables):
    plan = _plan(
        ScanNode(id="n0", table="docs"),
        SortNode(id="n1", input="n0", by=[SortBy(key="score", order="DESC")]),
        output="n1",
    )
    result = engine.execute(plan, tiny_tables)
    scores = list(result.output["score"])
    assert scores == sorted(scores, reverse=True)


# ── T22: TOPK ─────────────────────────────────────────────────────────────────

def test_topk(engine, tiny_tables):
    plan = _plan(
        ScanNode(id="n0", table="docs"),
        TopKNode(id="n1", input="n0", by=[SortBy(key="score", order="DESC")], k=2),
        output="n1",
    )
    result = engine.execute(plan, tiny_tables)
    assert len(result.output) == 2
    assert list(result.output["score"]) == [0.9, 0.7]


# ── T23: LIMIT ────────────────────────────────────────────────────────────────

def test_limit(engine, tiny_tables):
    plan = _plan(
        ScanNode(id="n0", table="docs"),
        LimitNode(id="n1", input="n0", n=1),
        output="n1",
    )
    result = engine.execute(plan, tiny_tables)
    assert len(result.output) == 1
    assert result.output["id"].iloc[0] == 1
