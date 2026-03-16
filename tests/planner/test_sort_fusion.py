"""
T-SLF-*: SortLimitFusionRule tests.
"""
from __future__ import annotations

from cadenza.catalog.catalog import CadenzaCatalog
from cadenza.common.logical import Plan
from cadenza.execution.oracle import ColumnOracle
from cadenza.planner.logical.rules.sort_fusion import SortLimitFusionRule

_SCHEMAS = {"docs": ["id", "text", "score"]}


def _plan(nodes_json, output):
    return Plan.model_validate({
        "version": "cadenza_plan_v1",
        "nodes": nodes_json,
        "output": output,
    })


def _sort_limit_plan():
    return _plan([
        {"id": "n0", "op": "SCAN", "table": "docs"},
        {"id": "n1", "op": "SORT", "input": "n0",
         "by": [{"key": "score", "order": "DESC"}]},
        {"id": "n2", "op": "LIMIT", "input": "n1", "n": 10},
    ], "n2")


def _sort_topk_same_plan():
    return _plan([
        {"id": "n0", "op": "SCAN", "table": "docs"},
        {"id": "n1", "op": "SORT", "input": "n0",
         "by": [{"key": "score", "order": "DESC"}]},
        {"id": "n2", "op": "TOPK", "input": "n1",
         "by": [{"key": "score", "order": "DESC"}], "k": 5},
    ], "n2")


def _sort_topk_diff_plan():
    return _plan([
        {"id": "n0", "op": "SCAN", "table": "docs"},
        {"id": "n1", "op": "SORT", "input": "n0",
         "by": [{"key": "score", "order": "DESC"}]},
        {"id": "n2", "op": "TOPK", "input": "n1",
         "by": [{"key": "id", "order": "ASC"}], "k": 5},
    ], "n2")


def test_slf01_applicable_sort_limit():
    cat = CadenzaCatalog()
    plan = _sort_limit_plan()
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = SortLimitFusionRule()
    assert "n2" in rule.applicable_nodes(plan, oracle, cat)


def test_slf02_applicable_sort_topk_same_keys():
    cat = CadenzaCatalog()
    plan = _sort_topk_same_plan()
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = SortLimitFusionRule()
    assert "n2" in rule.applicable_nodes(plan, oracle, cat)


def test_slf03_not_applicable_sort_topk_different_keys():
    cat = CadenzaCatalog()
    plan = _sort_topk_diff_plan()
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = SortLimitFusionRule()
    assert rule.applicable_nodes(plan, oracle, cat) == []


def test_slf04_apply_sort_limit_produces_topk():
    cat = CadenzaCatalog()
    plan = _sort_limit_plan()
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = SortLimitFusionRule()
    new_plan = rule.apply(plan, "n2", cat, oracle)
    assert len(new_plan.nodes) == 2   # SCAN + TOPK
    topk = new_plan.to_id_map()["n2"]
    assert topk.op == "TOPK"
    assert topk.k == 10
    assert topk.by[0].key == "score"
    assert topk.input == "n0"


def test_slf05_apply_sort_topk_removes_sort():
    cat = CadenzaCatalog()
    plan = _sort_topk_same_plan()
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = SortLimitFusionRule()
    new_plan = rule.apply(plan, "n2", cat, oracle)
    assert len(new_plan.nodes) == 2   # SCAN + TOPK (no SORT)
    assert "n1" not in new_plan.to_id_map()
    topk = new_plan.to_id_map()["n2"]
    assert topk.op == "TOPK"
    assert topk.input == "n0"
    assert new_plan.output == "n2"
