"""
T-FPC-*, T-FPM-*, T-FPJ-*: FilterPushdown rule tests.
"""
from __future__ import annotations

import json
import pytest

from cadenza.catalog.catalog import CadenzaCatalog, ColumnSpec, LogicalOpSpec
from cadenza.common.logical import Plan
from cadenza.execution.oracle import ColumnOracle
from cadenza.execution.plan_validator import PlanValidator
from cadenza.planner.logical.rules.filter_pushdown import (
    FilterPushdownCatalogRule,
    FilterPushdownJoinRule,
    FilterPushdownMapRule,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _cat_with_cls():
    cat = CadenzaCatalog()
    cat.register_logical(LogicalOpSpec(
        name="OpTextCls",
        op_type="MAP",
        modality="text",
        category="ATTRIBUTIVE",
        description="Classify text.",
        bindings={"input": "string"},
        outputs=[ColumnSpec(name="label", dtype="string"),
                 ColumnSpec(name="conf", dtype="float")],
    ))
    return cat


def _plan(nodes_json: list, output: str) -> Plan:
    return Plan.model_validate({
        "version": "cadenza_plan_v1",
        "nodes": nodes_json,
        "output": output,
    })


_SCHEMAS = {"docs": ["id", "text", "score"]}


# ── T-FPC: FilterPushdownCatalogRule ─────────────────────────────────────────

def _catalog_then_filter_plan(filter_where):
    return _plan([
        {"id": "n0", "op": "SCAN", "table": "docs"},
        {"id": "n1", "op": "CATALOG", "name": "OpTextCls",
         "input": "n0", "params": {"input": {"col": "text"}}, "output_prefix": "cls_"},
        {"id": "n2", "op": "FILTER", "input": "n1", "where": filter_where},
    ], "n2")


def test_fpc01_applicable_when_filter_uses_pre_catalog_col():
    cat = _cat_with_cls()
    plan = _catalog_then_filter_plan({"fn": "gt", "args": [{"col": "score"}, 0.5]})
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = FilterPushdownCatalogRule()
    assert "n2" in rule.applicable_nodes(plan, oracle, cat)


def test_fpc02_not_applicable_when_filter_uses_catalog_col():
    cat = _cat_with_cls()
    plan = _catalog_then_filter_plan({"fn": "eq", "args": [{"col": "cls_label"}, "positive"]})
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = FilterPushdownCatalogRule()
    assert rule.applicable_nodes(plan, oracle, cat) == []


def test_fpc03_not_applicable_when_upstream_is_not_catalog():
    cat = _cat_with_cls()
    plan = _plan([
        {"id": "n0", "op": "SCAN", "table": "docs"},
        {"id": "n1", "op": "FILTER", "input": "n0",
         "where": {"fn": "gt", "args": [{"col": "score"}, 0.5]}},
    ], "n1")
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = FilterPushdownCatalogRule()
    assert rule.applicable_nodes(plan, oracle, cat) == []


def test_fpc04_apply_swaps_order_and_plan_validates():
    cat = _cat_with_cls()
    plan = _catalog_then_filter_plan({"fn": "gt", "args": [{"col": "score"}, 0.5]})
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = FilterPushdownCatalogRule()
    new_plan = rule.apply(plan, "n2", cat, oracle)
    id_map = new_plan.to_id_map()
    # n1's id now holds the FILTER, n2's id holds the CATALOG
    assert id_map["n1"].op == "FILTER"
    assert id_map["n2"].op == "CATALOG"
    assert id_map["n1"].input == "n0"   # FILTER reads from SCAN
    assert id_map["n2"].input == "n1"   # CATALOG reads from FILTER


def test_fpc05_downstream_references_preserved():
    cat = _cat_with_cls()
    plan = _plan([
        {"id": "n0", "op": "SCAN", "table": "docs"},
        {"id": "n1", "op": "CATALOG", "name": "OpTextCls",
         "input": "n0", "params": {"input": {"col": "text"}}, "output_prefix": "cls_"},
        {"id": "n2", "op": "FILTER", "input": "n1",
         "where": {"fn": "gt", "args": [{"col": "score"}, 0.5]}},
        {"id": "n3", "op": "TOPK", "input": "n2",
         "by": [{"key": "score", "order": "DESC"}], "k": 5},
    ], "n3")
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = FilterPushdownCatalogRule()
    new_plan = rule.apply(plan, "n2", cat, oracle)
    # n3 still references n2 (now CATALOG)
    assert new_plan.to_id_map()["n3"].input == "n2"
    assert new_plan.to_id_map()["n2"].op == "CATALOG"


# ── T-FPM: FilterPushdownMapRule ──────────────────────────────────────────────

def _map_then_filter_plan(map_adds: dict, filter_where):
    return _plan([
        {"id": "n0", "op": "SCAN", "table": "docs"},
        {"id": "n1", "op": "MAP", "input": "n0", "adds": map_adds},
        {"id": "n2", "op": "FILTER", "input": "n1", "where": filter_where},
    ], "n2")


def test_fpm01_applicable_when_filter_uses_pre_map_col():
    cat = CadenzaCatalog()
    plan = _map_then_filter_plan(
        {"word_count": {"fn": "len", "args": ["text"]}},
        {"fn": "gt", "args": [{"col": "score"}, 0.5]},
    )
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = FilterPushdownMapRule()
    assert "n2" in rule.applicable_nodes(plan, oracle, cat)


def test_fpm02_not_applicable_when_filter_uses_map_added_col():
    cat = CadenzaCatalog()
    plan = _map_then_filter_plan(
        {"word_count": {"fn": "len", "args": ["text"]}},
        {"fn": "gt", "args": [{"col": "word_count"}, 100]},
    )
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = FilterPushdownMapRule()
    assert rule.applicable_nodes(plan, oracle, cat) == []


def test_fpm03_apply_swaps_order_and_plan_validates():
    cat = CadenzaCatalog()
    plan = _map_then_filter_plan(
        {"word_count": {"fn": "len", "args": ["text"]}},
        {"fn": "gt", "args": [{"col": "score"}, 0.5]},
    )
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = FilterPushdownMapRule()
    new_plan = rule.apply(plan, "n2", cat, oracle)
    id_map = new_plan.to_id_map()
    assert id_map["n1"].op == "FILTER"
    assert id_map["n2"].op == "MAP"
    assert id_map["n1"].input == "n0"
    assert id_map["n2"].input == "n1"


# ── T-FPJ: FilterPushdownJoinRule ─────────────────────────────────────────────

_JOIN_SCHEMAS = {"docs": ["id", "text", "score"], "meta": ["id", "tag"]}


def _join_then_filter_plan(how: str, filter_where):
    return _plan([
        {"id": "n0", "op": "SCAN", "table": "docs"},
        {"id": "n1", "op": "SCAN", "table": "meta"},
        {"id": "n2", "op": "JOIN", "left": "n0", "right": "n1",
         "on": [{"left": "id", "right": "id"}], "how": how},
        {"id": "n3", "op": "FILTER", "input": "n2", "where": filter_where},
    ], "n3")


def test_fpj01_applicable_inner_join_left_cols():
    cat = CadenzaCatalog()
    plan = _join_then_filter_plan("INNER", {"fn": "gt", "args": [{"col": "score"}, 0.5]})
    oracle = ColumnOracle(plan, _JOIN_SCHEMAS, cat)
    rule = FilterPushdownJoinRule()
    assert "n3" in rule.applicable_nodes(plan, oracle, cat)


def test_fpj02_applicable_inner_join_right_cols():
    cat = CadenzaCatalog()
    plan = _join_then_filter_plan("INNER", {"fn": "eq", "args": [{"col": "tag"}, "important"]})
    oracle = ColumnOracle(plan, _JOIN_SCHEMAS, cat)
    rule = FilterPushdownJoinRule()
    assert "n3" in rule.applicable_nodes(plan, oracle, cat)


def test_fpj03_not_applicable_when_filter_spans_both_sides():
    cat = CadenzaCatalog()
    plan = _join_then_filter_plan("INNER", {"fn": "and", "args": [
        {"fn": "gt", "args": [{"col": "score"}, 0.5]},
        {"fn": "eq", "args": [{"col": "tag"}, "important"]},
    ]})
    oracle = ColumnOracle(plan, _JOIN_SCHEMAS, cat)
    rule = FilterPushdownJoinRule()
    assert rule.applicable_nodes(plan, oracle, cat) == []


def test_fpj04_applicable_left_join_filter_on_left():
    cat = CadenzaCatalog()
    plan = _join_then_filter_plan("LEFT", {"fn": "gt", "args": [{"col": "score"}, 0.5]})
    oracle = ColumnOracle(plan, _JOIN_SCHEMAS, cat)
    rule = FilterPushdownJoinRule()
    assert "n3" in rule.applicable_nodes(plan, oracle, cat)


def test_fpj05_not_applicable_left_join_filter_on_right():
    cat = CadenzaCatalog()
    plan = _join_then_filter_plan("LEFT", {"fn": "eq", "args": [{"col": "tag"}, "important"]})
    oracle = ColumnOracle(plan, _JOIN_SCHEMAS, cat)
    rule = FilterPushdownJoinRule()
    assert rule.applicable_nodes(plan, oracle, cat) == []


def test_fpj06_apply_moves_filter_before_join_input():
    cat = CadenzaCatalog()
    plan = _join_then_filter_plan("INNER", {"fn": "gt", "args": [{"col": "score"}, 0.5]})
    oracle = ColumnOracle(plan, _JOIN_SCHEMAS, cat)
    rule = FilterPushdownJoinRule()
    new_plan = rule.apply(plan, "n3", cat, oracle)
    id_map = new_plan.to_id_map()
    # n2's id now holds the FILTER, n3's id now holds the JOIN
    assert id_map["n2"].op == "FILTER"
    assert id_map["n3"].op == "JOIN"
    assert id_map["n2"].input == "n0"   # FILTER reads from left SCAN
    assert id_map["n3"].left == "n2"    # JOIN's left input is the new FILTER
