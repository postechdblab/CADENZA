"""
T-RE-*: RuleEnumerator tests.
"""
from __future__ import annotations

from cadenza.catalog.catalog import CadenzaCatalog, ColumnSpec, LogicalOpSpec
from cadenza.common.logical import Plan
from cadenza.planner.logical.enumerator import RuleEnumerator
from cadenza.planner.logical.rules import (
    DecomposableExtractionRule,
    FilterFusionRule,
    FilterPushdownCatalogRule,
    SortLimitFusionRule,
)

_SCHEMAS = {"docs": ["id", "text", "score"]}


def _plan(nodes_json, output):
    return Plan.model_validate({
        "version": "cadenza_plan_v1",
        "nodes": nodes_json,
        "output": output,
    })


def _cat_with_cls(decomposable=False):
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
        decomposable=decomposable,
    ))
    return cat


# ── T-RE-01: no rules → returns [original] ───────────────────────────────────

def test_re01_no_rules_returns_original_only():
    cat = CadenzaCatalog()
    plan = _plan([
        {"id": "n0", "op": "SCAN", "table": "docs"},
    ], "n0")
    enumerator = RuleEnumerator(cat, rules=[])
    result = enumerator.enumerate(plan, _SCHEMAS)
    assert len(result) == 1
    assert result[0].output == "n0"


# ── T-RE-02: exact rule matches → rewritten plan ─────────────────────────────

def test_re02_exact_rule_rewrites_plan():
    cat = _cat_with_cls()
    plan = _plan([
        {"id": "n0", "op": "SCAN", "table": "docs"},
        {"id": "n1", "op": "CATALOG", "name": "OpTextCls",
         "input": "n0", "params": {"input": {"col": "text"}}, "output_prefix": "cls_"},
        {"id": "n2", "op": "FILTER", "input": "n1",
         "where": {"fn": "gt", "args": [{"col": "score"}, 0.5]}},
    ], "n2")
    enumerator = RuleEnumerator(cat, rules=[FilterPushdownCatalogRule()])
    result = enumerator.enumerate(plan, _SCHEMAS)
    assert len(result) == 1
    # Structural rewrite: FILTER should now be before CATALOG
    id_map = result[0].to_id_map()
    assert id_map["n1"].op == "FILTER"
    assert id_map["n2"].op == "CATALOG"


# ── T-RE-03: approximate rule → [original, transformed] ──────────────────────

def test_re03_approximate_rule_returns_original_and_variant():
    cat = _cat_with_cls(decomposable=True)
    plan = _plan([
        {"id": "n0", "op": "SCAN", "table": "docs"},
        {"id": "n1", "op": "CATALOG", "name": "OpTextCls",
         "input": "n0", "params": {"input": {"col": "text"}}, "output_prefix": "cls_"},
    ], "n1")
    enumerator = RuleEnumerator(cat, rules=[DecomposableExtractionRule()])
    result = enumerator.enumerate(plan, _SCHEMAS)
    assert len(result) == 2
    # Original is first
    assert result[0].to_id_map()["n1"].op == "CATALOG"
    assert len(result[0].nodes) == 2
    # Variant has FLAT_MAP inserted
    assert len(result[1].nodes) == 3


# ── T-RE-04: original plan always first ──────────────────────────────────────

def test_re04_original_always_first():
    cat = _cat_with_cls(decomposable=True)
    plan = _plan([
        {"id": "n0", "op": "SCAN", "table": "docs"},
        {"id": "n1", "op": "CATALOG", "name": "OpTextCls",
         "input": "n0", "params": {"input": {"col": "text"}}, "output_prefix": "cls_"},
    ], "n1")
    enumerator = RuleEnumerator(cat, rules=[DecomposableExtractionRule()])
    result = enumerator.enumerate(plan, _SCHEMAS)
    # First result has same node count as original (no extra FLAT_MAP)
    assert len(result[0].nodes) == 2


# ── T-RE-05: multiple exact rules applied in sequence ────────────────────────

def test_re05_multiple_exact_rules_applied_sequentially():
    cat = _cat_with_cls()
    # Two exact rules both fire: FilterPushdown + FilterFusion
    plan = _plan([
        {"id": "n0", "op": "SCAN", "table": "docs"},
        {"id": "n1", "op": "CATALOG", "name": "OpTextCls",
         "input": "n0", "params": {"input": {"col": "text"}}, "output_prefix": "cls_"},
        {"id": "n2", "op": "FILTER", "input": "n1",
         "where": {"fn": "gt", "args": [{"col": "score"}, 0.5]}},
        {"id": "n3", "op": "FILTER", "input": "n2",
         "where": {"fn": "ne", "args": [{"col": "id"}, "bad"]}},
    ], "n3")
    enumerator = RuleEnumerator(
        cat, rules=[FilterPushdownCatalogRule(), FilterFusionRule()]
    )
    result = enumerator.enumerate(plan, _SCHEMAS)
    assert len(result) == 1   # only one structural plan
    new_plan = result[0]
    # Both exact rules fired: pushdown + fusion should both have run
    # After pushdown: FILTER(score>0.5) is before CATALOG
    # After fusion: two FILTERs merged into one
    filter_nodes = [n for n in new_plan.nodes if n.op == "FILTER"]
    assert len(filter_nodes) == 1
    assert filter_nodes[0].where["fn"] == "and"


# ── T-RE-06: exact + approximate both match ───────────────────────────────────

def test_re06_exact_and_approximate_combined():
    cat = _cat_with_cls(decomposable=True)
    # Plan: CATALOG → FILTER (exact pushdown fires) + decomposable (approx fires)
    plan = _plan([
        {"id": "n0", "op": "SCAN", "table": "docs"},
        {"id": "n1", "op": "CATALOG", "name": "OpTextCls",
         "input": "n0", "params": {"input": {"col": "text"}}, "output_prefix": "cls_"},
        {"id": "n2", "op": "FILTER", "input": "n1",
         "where": {"fn": "gt", "args": [{"col": "score"}, 0.5]}},
    ], "n2")
    enumerator = RuleEnumerator(
        cat, rules=[FilterPushdownCatalogRule(), DecomposableExtractionRule()]
    )
    result = enumerator.enumerate(plan, _SCHEMAS)
    # [structurally-rewritten, rewritten+decomposed]
    assert len(result) == 2
    # First: exact rewrite applied (FILTER pushed before CATALOG)
    assert result[0].to_id_map()["n1"].op == "FILTER"
    # Second: approximate variant on top of exact rewrite (FLAT_MAP inserted)
    flat_nodes = [n for n in result[1].nodes if n.op == "FLAT_MAP"]
    assert len(flat_nodes) == 1
