"""
T-FF-*: FilterFusionRule tests.
"""
from __future__ import annotations

from cadenza.catalog.catalog import CadenzaCatalog
from cadenza.common.logical import Plan
from cadenza.execution.oracle import ColumnOracle
from cadenza.planner.logical.rules.filter_fusion import FilterFusionRule

_SCHEMAS = {"docs": ["id", "text", "score"]}


def _plan(nodes_json, output):
    return Plan.model_validate({
        "version": "cadenza_plan_v1",
        "nodes": nodes_json,
        "output": output,
    })


def _two_filter_plan():
    return _plan([
        {"id": "n0", "op": "SCAN", "table": "docs"},
        {"id": "n1", "op": "FILTER", "input": "n0",
         "where": {"fn": "gt", "args": [{"col": "score"}, 0.5]}},
        {"id": "n2", "op": "FILTER", "input": "n1",
         "where": {"fn": "ne", "args": [{"col": "id"}, "bad"]}},
    ], "n2")


def test_ff01_applicable_on_consecutive_filters():
    cat = CadenzaCatalog()
    plan = _two_filter_plan()
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = FilterFusionRule()
    assert "n2" in rule.applicable_nodes(plan, oracle, cat)


def test_ff02_not_applicable_when_upstream_is_not_filter():
    cat = CadenzaCatalog()
    plan = _plan([
        {"id": "n0", "op": "SCAN", "table": "docs"},
        {"id": "n1", "op": "FILTER", "input": "n0",
         "where": {"fn": "gt", "args": [{"col": "score"}, 0.5]}},
    ], "n1")
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = FilterFusionRule()
    assert rule.applicable_nodes(plan, oracle, cat) == []


def test_ff03_apply_produces_single_filter_with_and_predicate():
    cat = CadenzaCatalog()
    plan = _two_filter_plan()
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = FilterFusionRule()
    new_plan = rule.apply(plan, "n2", cat, oracle)
    assert len(new_plan.nodes) == 2   # SCAN + merged FILTER
    merged = new_plan.to_id_map()["n2"]
    assert merged.op == "FILTER"
    assert merged.where["fn"] == "and"
    assert len(merged.where["args"]) == 2


def test_ff04_merged_node_keeps_downstream_id_all_refs_preserved():
    cat = CadenzaCatalog()
    plan = _plan([
        {"id": "n0", "op": "SCAN", "table": "docs"},
        {"id": "n1", "op": "FILTER", "input": "n0",
         "where": {"fn": "gt", "args": [{"col": "score"}, 0.5]}},
        {"id": "n2", "op": "FILTER", "input": "n1",
         "where": {"fn": "ne", "args": [{"col": "id"}, "bad"]}},
        {"id": "n3", "op": "TOPK", "input": "n2",
         "by": [{"key": "score", "order": "DESC"}], "k": 5},
    ], "n3")
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = FilterFusionRule()
    new_plan = rule.apply(plan, "n2", cat, oracle)
    # n3 still references n2
    assert new_plan.to_id_map()["n3"].input == "n2"
    # n1 is gone
    assert "n1" not in new_plan.to_id_map()


def test_ff05_plan_validates_after_fusion():
    cat = CadenzaCatalog()
    plan = _two_filter_plan()
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = FilterFusionRule()
    new_plan = rule.apply(plan, "n2", cat, oracle)
    # Should construct without error (Plan validates on construction)
    assert new_plan.output == "n2"
    assert len(new_plan.nodes) == 2
