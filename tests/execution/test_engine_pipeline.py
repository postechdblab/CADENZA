"""
M9 end-to-end pipeline tests — T31–T36.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pandas as pd
import pytest

from cadenza.catalog.catalog import CadenzaCatalog
from cadenza.common.logical import (
    AntiJoinNode,
    CatalogNode,
    FilterNode,
    FlatMapEmitFrom,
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
    TopKNode,
    TuneSpec,
    UnionNode,
)
from cadenza.execution.engine import CadenzaEngine
from cadenza.execution.result import ExecutionError
from tests.execution.conftest import _MockFlatMapOp, _MockMapOp, _make_catalog


def _plan(*nodes, output: str) -> Plan:
    return Plan(nodes=list(nodes), output=output)


@pytest.fixture
def rm() -> MagicMock:
    return MagicMock(name="ResourceManager")


# ── T31: SCAN → CATALOG(MAP) → FILTER → PROJECT ───────────────────────────────

def test_pipeline_scan_catalog_filter_project(tiny_tables, rm):
    op = _MockMapOp()
    catalog = _make_catalog("MockOp", op)
    engine = CadenzaEngine(catalog=catalog, rm=rm)

    plan = _plan(
        ScanNode(id="n0", table="docs"),
        CatalogNode(id="n1", name="MockOp", input="n0", output_prefix="op_"),
        FilterNode(id="n2", input="n1",
                   where={"fn": "gt", "args": [{"col": "score"}, 0.5]}),
        ProjectNode(id="n3", input="n2", keep=["id", "op_out"]),
        output="n3",
    )
    result = engine.execute(plan, tiny_tables)
    from cadenza.common.constants import TRACK_ID_COL
    assert {"id", "op_out", TRACK_ID_COL} <= set(result.output.columns)
    assert list(result.output["op_out"]) == ["x", "x"]
    assert set(result.output["id"]) == {2, 3}


# ── T32: SCAN → CATALOG(FLAT_MAP) → REDUCE → TOPK ────────────────────────────

def test_pipeline_scan_catalog_flatmap_reduce_topk(tiny_tables, rm):
    op = _MockFlatMapOp()
    catalog = _make_catalog("FlatOp", op)
    engine = CadenzaEngine(catalog=catalog, rm=rm)

    plan = _plan(
        ScanNode(id="n0", table="docs"),
        CatalogNode(id="n1", name="FlatOp", input="n0", output_prefix="op_"),
        ReduceNode(
            id="n2",
            input="n1",
            group_by=["id"],
            measures=[Measure(agg="COUNT", input="op_out", output="cnt")],
        ),
        TopKNode(id="n3", input="n2", by=[SortBy(key="cnt", order="DESC")], k=2),
        output="n3",
    )
    result = engine.execute(plan, tiny_tables)
    # FLAT_MAP doubles each row (3 input → 6 rows)
    # REDUCE: each id gets count=2 → all equal
    assert len(result.output) == 2  # TOPK k=2


# ── T33: SCAN×2 → JOIN → CATALOG(MAP) → PROJECT ──────────────────────────────

def test_pipeline_two_scans_join_catalog_project(rm):
    op = _MockMapOp()
    catalog = _make_catalog("MockOp", op)
    engine = CadenzaEngine(catalog=catalog, rm=rm)

    left = pd.DataFrame({"id": [1, 2], "val": ["a", "b"]})
    right = pd.DataFrame({"id": [2], "extra": ["x"]})
    on = [JoinOn(left="id", right="id")]

    plan = _plan(
        ScanNode(id="l", table="left"),
        ScanNode(id="r", table="right"),
        JoinNode(id="j", left="l", right="r", on=on),
        CatalogNode(id="c", name="MockOp", input="j", output_prefix="op_"),
        ProjectNode(id="p", input="c", keep=["id", "op_out"]),
        output="p",
    )
    result = engine.execute(plan, {"left": left, "right": right})
    assert len(result.output) == 1  # only id=2 joins
    assert result.output["id"].iloc[0] == 2
    assert result.output["op_out"].iloc[0] == "x"


# ── T34: SCAN×2 → UNION → FILTER ─────────────────────────────────────────────

def test_pipeline_union_then_filter():
    engine = CadenzaEngine(catalog=CadenzaCatalog(), rm=None)

    t1 = pd.DataFrame({"score": [0.3, 0.8]})
    t2 = pd.DataFrame({"score": [0.1, 0.9]})

    plan = _plan(
        ScanNode(id="s1", table="t1"),
        ScanNode(id="s2", table="t2"),
        UnionNode(
            id="u",
            inputs=["s1", "s2"],
            **{"schema": ["score"]},
            align={
                "s1": {"score": "score"},
                "s2": {"score": "score"},
            },
            all=True,
        ),
        FilterNode(id="f", input="u",
                   where={"fn": "gt", "args": [{"col": "score"}, 0.5]}),
        output="f",
    )
    result = engine.execute(plan, {"t1": t1, "t2": t2})
    assert set(result.output["score"]) == {0.8, 0.9}


# ── T35: SCAN×2 → SEMI_JOIN → PROJECT, no column pollution ───────────────────

def test_pipeline_semi_join_then_project():
    engine = CadenzaEngine(catalog=CadenzaCatalog(), rm=None)

    left = pd.DataFrame({"id": [1, 2, 3], "val": ["a", "b", "c"]})
    right = pd.DataFrame({"id": [2, 3], "extra_col": ["x", "y"]})
    on = [JoinOn(left="id", right="id")]

    plan = _plan(
        ScanNode(id="l", table="left"),
        ScanNode(id="r", table="right"),
        SemiJoinNode(id="sj", left="l", right="r", on=on),
        ProjectNode(id="p", input="sj", keep=["id", "val"]),
        output="p",
    )
    result = engine.execute(plan, {"left": left, "right": right})
    assert list(result.output["id"]) == [2, 3]
    assert {"id", "val"} <= set(result.output.columns)
    assert "extra_col" not in result.output.columns
    assert "_merge" not in result.output.columns


# ── T36: FILTER error in pipeline propagates ExecutionError ───────────────────

def test_pipeline_strict_filter_propagates_error(tiny_tables):
    engine = CadenzaEngine(catalog=CadenzaCatalog(), rm=None, strict=True)

    plan = _plan(
        ScanNode(id="n0", table="docs"),
        FilterNode(id="n1", input="n0",
                   where={"fn": "gt", "args": [{"col": "score"}, 0.5]}),
        FilterNode(id="n2", input="n1",
                   where={"fn": "regex_match", "args": [{"col": "text"}, "[invalid"]}),
        LimitNode(id="n3", input="n2", n=1),
        output="n3",
    )
    with pytest.raises(ExecutionError):
        engine.execute(plan, tiny_tables)
