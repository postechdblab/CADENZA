"""
Tests for execution/oracle.py — ColumnOracle and build_lineage.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import pandas as pd

from cadenza.catalog.catalog import CadenzaCatalog
from cadenza.common.logical import (
    AntiJoinNode,
    CatalogNode,
    DistinctNode,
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
    UnionNode,
    ExprCall,
)
from cadenza.execution.oracle import ColumnOracle, build_lineage, schema_after
from tests.execution.conftest import _make_catalog, _MockMapOp


def _plan(*nodes, output: str) -> Plan:
    return Plan(nodes=list(nodes), output=output)


_TABLE_SCHEMAS = {
    "docs": ["id", "text", "score"],
    "meta": ["id", "tag"],
}

_EMPTY_CAT = CadenzaCatalog()


# ── schema_after unit tests ───────────────────────────────────────────────────

class TestSchemaAfter:

    def test_scan_returns_table_schema(self):
        node = ScanNode(id="n0", table="docs")
        cols = schema_after(node, [], _EMPTY_CAT, _TABLE_SCHEMAS)
        assert cols == ["id", "text", "score"]

    def test_scan_missing_table_returns_empty(self):
        node = ScanNode(id="n0", table="ghost")
        cols = schema_after(node, [], _EMPTY_CAT, _TABLE_SCHEMAS)
        assert cols == []

    def test_project_keep_and_rename(self):
        node = ProjectNode(id="n1", input="n0", keep=["id", "text"], rename={"id": "doc_id"})
        cols = schema_after(node, ["id", "text", "score"], _EMPTY_CAT, _TABLE_SCHEMAS)
        assert cols == ["doc_id", "text"]

    def test_project_keep_no_rename(self):
        node = ProjectNode(id="n1", input="n0", keep=["score"])
        cols = schema_after(node, ["id", "text", "score"], _EMPTY_CAT, _TABLE_SCHEMAS)
        assert cols == ["score"]

    def test_filter_preserves_schema(self):
        node = FilterNode(id="n1", input="n0", where={"fn": "gt", "args": [{"col": "score"}, 0.5]})
        cols = schema_after(node, ["id", "text", "score"], _EMPTY_CAT, _TABLE_SCHEMAS)
        assert cols == ["id", "text", "score"]

    def test_map_adds_new_columns(self):
        node = MapNode(id="n1", input="n0", adds={"lower_text": ExprCall(fn="lower", args=["text"])})
        cols = schema_after(node, ["id", "text", "score"], _EMPTY_CAT, _TABLE_SCHEMAS)
        assert cols == ["id", "text", "score", "lower_text"]

    def test_map_does_not_duplicate_existing(self):
        # Adding a column with the same name as existing: don't duplicate
        node = MapNode(id="n1", input="n0", adds={"score": ExprCall(fn="lower", args=["text"])})
        cols = schema_after(node, ["id", "text", "score"], _EMPTY_CAT, _TABLE_SCHEMAS)
        assert cols == ["id", "text", "score"]

    def test_flat_map_from_col(self):
        emit = FlatMapEmitFrom(**{"from": "items", "as": "item"})
        node = FlatMapNode(id="n1", input="n0", emit=emit)
        cols = schema_after(node, ["id", "items"], _EMPTY_CAT, _TABLE_SCHEMAS)
        assert "item" in cols
        assert "items" not in cols

    def test_flat_map_fn_adds_col(self):
        emit = FlatMapEmitFn(**{"fn": "split_regex", "args": ["text", {"lit": r"\s+"}], "as": "token"})
        node = FlatMapNode(id="n1", input="n0", emit=emit)
        cols = schema_after(node, ["id", "text"], _EMPTY_CAT, _TABLE_SCHEMAS)
        assert "token" in cols

    def test_semi_join_left_only(self):
        node = SemiJoinNode(id="sj", left="l", right="r", on=[JoinOn(left="id", right="id")])
        left_schema = ["id", "val"]
        cols = schema_after(node, left_schema, _EMPTY_CAT, _TABLE_SCHEMAS)
        assert cols == ["id", "val"]

    def test_anti_join_left_only(self):
        node = AntiJoinNode(id="aj", left="l", right="r", on=[JoinOn(left="id", right="id")])
        left_schema = ["id", "val"]
        cols = schema_after(node, left_schema, _EMPTY_CAT, _TABLE_SCHEMAS)
        assert cols == ["id", "val"]

    def test_reduce_count(self):
        node = ReduceNode(
            id="n1", input="n0",
            group_by=["cat"],
            measures=[Measure(agg="COUNT", input="id", output="cnt")],
        )
        cols = schema_after(node, ["cat", "id", "score"], _EMPTY_CAT, _TABLE_SCHEMAS)
        assert cols == ["cat", "cnt"]

    def test_reduce_pick_best(self):
        node = ReduceNode(
            id="n1", input="n0",
            group_by=["cat"],
            measures=[Measure(agg="PICK_BEST", score="score", take=["text"], output_prefix="best_")],
        )
        cols = schema_after(node, ["cat", "text", "score"], _EMPTY_CAT, _TABLE_SCHEMAS)
        assert "best_text" in cols
        assert "cat" in cols

    def test_distinct_preserves_schema(self):
        node = DistinctNode(id="n1", input="n0", subset=["id"])
        cols = schema_after(node, ["id", "val"], _EMPTY_CAT, _TABLE_SCHEMAS)
        assert cols == ["id", "val"]

    def test_sort_preserves_schema(self):
        node = SortNode(id="n1", input="n0", by=[SortBy(key="score", order="DESC")])
        cols = schema_after(node, ["id", "score"], _EMPTY_CAT, _TABLE_SCHEMAS)
        assert cols == ["id", "score"]

    def test_topk_preserves_schema(self):
        node = TopKNode(id="n1", input="n0", by=[SortBy(key="score", order="DESC")], k=5)
        cols = schema_after(node, ["id", "score"], _EMPTY_CAT, _TABLE_SCHEMAS)
        assert cols == ["id", "score"]

    def test_limit_preserves_schema(self):
        node = LimitNode(id="n1", input="n0", n=10)
        cols = schema_after(node, ["id", "score"], _EMPTY_CAT, _TABLE_SCHEMAS)
        assert cols == ["id", "score"]

    def test_union_returns_schema_cols(self):
        node = UnionNode(
            id="u", inputs=["s1", "s2"],
            **{"schema": ["score"]},
            align={"s1": {"score": "score"}, "s2": {"score": "val"}},
            all=True,
        )
        cols = schema_after(node, [], _EMPTY_CAT, _TABLE_SCHEMAS)
        assert cols == ["score"]


# ── build_lineage ─────────────────────────────────────────────────────────────

class TestBuildLineage:

    def test_scan_only(self):
        plan = _plan(ScanNode(id="n0", table="docs"), output="n0")
        lineage = build_lineage(plan, _TABLE_SCHEMAS, _EMPTY_CAT)
        assert lineage["n0"] == ["id", "text", "score"]

    def test_scan_filter(self):
        plan = _plan(
            ScanNode(id="n0", table="docs"),
            FilterNode(id="n1", input="n0", where={"fn": "gt", "args": [{"col": "score"}, 0.5]}),
            output="n1",
        )
        lineage = build_lineage(plan, _TABLE_SCHEMAS, _EMPTY_CAT)
        assert lineage["n1"] == ["id", "text", "score"]

    def test_scan_map_adds_column(self):
        plan = _plan(
            ScanNode(id="n0", table="docs"),
            MapNode(id="n1", input="n0", adds={"low": ExprCall(fn="lower", args=["text"])}),
            output="n1",
        )
        lineage = build_lineage(plan, _TABLE_SCHEMAS, _EMPTY_CAT)
        assert "low" in lineage["n1"]
        assert "text" in lineage["n1"]

    def test_scan_project_renames(self):
        plan = _plan(
            ScanNode(id="n0", table="docs"),
            ProjectNode(id="n1", input="n0", keep=["id", "text"], rename={"id": "doc_id"}),
            output="n1",
        )
        lineage = build_lineage(plan, _TABLE_SCHEMAS, _EMPTY_CAT)
        assert lineage["n1"] == ["doc_id", "text"]

    def test_join_merges_schemas(self):
        plan = _plan(
            ScanNode(id="l", table="docs"),
            ScanNode(id="r", table="meta"),
            JoinNode(id="j", left="l", right="r", on=[JoinOn(left="id", right="id")]),
            output="j",
        )
        lineage = build_lineage(plan, _TABLE_SCHEMAS, _EMPTY_CAT)
        # left: [id, text, score], right: [id, tag] → merged: [id, text, score, tag]
        assert "id" in lineage["j"]
        assert "text" in lineage["j"]
        assert "score" in lineage["j"]
        assert "tag" in lineage["j"]
        assert lineage["j"].count("id") == 1  # no duplicate

    def test_semi_join_left_only(self):
        plan = _plan(
            ScanNode(id="l", table="docs"),
            ScanNode(id="r", table="meta"),
            SemiJoinNode(id="sj", left="l", right="r", on=[JoinOn(left="id", right="id")]),
            output="sj",
        )
        lineage = build_lineage(plan, _TABLE_SCHEMAS, _EMPTY_CAT)
        assert "tag" not in lineage["sj"]
        assert "text" in lineage["sj"]

    def test_anti_join_left_only(self):
        plan = _plan(
            ScanNode(id="l", table="docs"),
            ScanNode(id="r", table="meta"),
            AntiJoinNode(id="aj", left="l", right="r", on=[JoinOn(left="id", right="id")]),
            output="aj",
        )
        lineage = build_lineage(plan, _TABLE_SCHEMAS, _EMPTY_CAT)
        assert "tag" not in lineage["aj"]

    def test_reduce_schema(self):
        plan = _plan(
            ScanNode(id="n0", table="docs"),
            ReduceNode(
                id="n1", input="n0",
                group_by=["id"],
                measures=[Measure(agg="COUNT", input="text", output="cnt")],
            ),
            output="n1",
        )
        lineage = build_lineage(plan, _TABLE_SCHEMAS, _EMPTY_CAT)
        assert lineage["n1"] == ["id", "cnt"]

    def test_union_schema(self):
        plan = _plan(
            ScanNode(id="s1", table="docs"),
            ScanNode(id="s2", table="meta"),
            UnionNode(
                id="u", inputs=["s1", "s2"],
                **{"schema": ["score"]},
                align={"s1": {"score": "score"}, "s2": {"score": "id"}},
                all=True,
            ),
            output="u",
        )
        lineage = build_lineage(plan, _TABLE_SCHEMAS, _EMPTY_CAT)
        assert lineage["u"] == ["score"]


# ── ColumnOracle ──────────────────────────────────────────────────────────────

class TestColumnOracle:

    def _make_oracle(self):
        plan = _plan(
            ScanNode(id="s", table="docs"),
            FilterNode(id="f", input="s", where={"fn": "gt", "args": [{"col": "score"}, 0.5]}),
            MapNode(id="m", input="f", adds={"low": ExprCall(fn="lower", args=["text"])}),
            output="m",
        )
        return ColumnOracle(plan, _TABLE_SCHEMAS, _EMPTY_CAT)

    def test_columns_after_scan(self):
        oracle = self._make_oracle()
        assert oracle.columns_after("s") == ["id", "text", "score"]

    def test_columns_after_filter(self):
        oracle = self._make_oracle()
        assert oracle.columns_after("f") == ["id", "text", "score"]

    def test_columns_after_map(self):
        oracle = self._make_oracle()
        cols = oracle.columns_after("m")
        assert "low" in cols
        assert "text" in cols

    def test_columns_before_filter(self):
        oracle = self._make_oracle()
        # Before filter = output of scan
        assert oracle.columns_before("f") == ["id", "text", "score"]

    def test_columns_before_map(self):
        oracle = self._make_oracle()
        # Before map = output of filter
        assert oracle.columns_before("m") == ["id", "text", "score"]

    def test_columns_before_scan_is_empty(self):
        oracle = self._make_oracle()
        assert oracle.columns_before("s") == []

    def test_all_lineage_returns_full_dict(self):
        oracle = self._make_oracle()
        lineage = oracle.all_lineage()
        assert set(lineage.keys()) == {"s", "f", "m"}

    def test_join_columns_before_is_left(self):
        plan = _plan(
            ScanNode(id="l", table="docs"),
            ScanNode(id="r", table="meta"),
            JoinNode(id="j", left="l", right="r", on=[JoinOn(left="id", right="id")]),
            output="j",
        )
        oracle = ColumnOracle(plan, _TABLE_SCHEMAS, _EMPTY_CAT)
        # columns_before JOIN = left schema
        assert oracle.columns_before("j") == ["id", "text", "score"]
        # right_columns_before JOIN = right schema
        assert oracle.columns_before("j") != oracle.right_columns_before("j")
        assert "tag" in oracle.right_columns_before("j")

    def test_right_columns_before_non_join_is_empty(self):
        oracle = self._make_oracle()
        assert oracle.right_columns_before("f") == []

    def test_unknown_node_returns_empty(self):
        oracle = self._make_oracle()
        assert oracle.columns_after("nonexistent") == []
        assert oracle.columns_before("nonexistent") == []
