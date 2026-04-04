"""
T-DE-*: DecomposableExtractionRule tests.
"""
from __future__ import annotations

from cadenza.catalog.catalog import CadenzaCatalog, ColumnSpec, LogicalOpSpec
from cadenza.common.logical import Plan
from cadenza.execution.oracle import ColumnOracle
from cadenza.planner.logical.rules.decompose import DecomposableExtractionRule

_SCHEMAS = {"docs": ["id", "text", "score"]}


def _plan(nodes_json, output):
    return Plan.model_validate({
        "version": "cadenza_plan_v1",
        "nodes": nodes_json,
        "output": output,
    })


def _cat(decomposable: bool) -> CadenzaCatalog:
    cat = CadenzaCatalog()
    cat.register_logical(LogicalOpSpec(
        name="OpExtract",
        op_type="MAP",
        modality="text",
        category="ATTRIBUTIVE",
        description="Extract entities.",
        bindings={"input": "string"},
        outputs=[ColumnSpec(name="entity", dtype="string")],
        decomposable=decomposable,
    ))
    return cat


def _catalog_plan():
    return _plan([
        {"id": "n0", "op": "SCAN", "table": "docs"},
        {"id": "n1", "op": "CATALOG", "name": "OpExtract",
         "input": "n0", "params": {"input": {"col": "text"}}},
    ], "n1")


def test_de01_applicable_when_decomposable_true():
    cat = _cat(decomposable=True)
    plan = _catalog_plan()
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = DecomposableExtractionRule()
    assert "n1" in rule.applicable_nodes(plan, oracle, cat)


def test_de02_not_applicable_when_decomposable_false():
    cat = _cat(decomposable=False)
    plan = _catalog_plan()
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = DecomposableExtractionRule()
    assert rule.applicable_nodes(plan, oracle, cat) == []


def test_de03_apply_inserts_flat_map_upstream():
    cat = _cat(decomposable=True)
    plan = _catalog_plan()
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = DecomposableExtractionRule()
    new_plan = rule.apply(plan, "n1", cat, oracle)
    id_map = new_plan.to_id_map()
    # Original n1 (CATALOG) still present
    assert id_map["n1"].op == "CATALOG"
    # A new FLAT_MAP node was inserted
    flat_nodes = [n for n in new_plan.nodes if n.op == "FLAT_MAP"]
    assert len(flat_nodes) == 1
    flat = flat_nodes[0]
    assert flat.input == "n0"   # FLAT_MAP reads from SCAN


def test_de04_apply_rebinds_primary_slot_to_chunk():
    cat = _cat(decomposable=True)
    plan = _catalog_plan()
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = DecomposableExtractionRule()
    new_plan = rule.apply(plan, "n1", cat, oracle)
    catalog_node = new_plan.to_id_map()["n1"]
    # Primary bind slot should now reference "chunk"
    resolved = catalog_node.resolved_params()
    col_refs = [v["col"] for v in resolved.values() if isinstance(v, dict) and "col" in v]
    assert "chunk" in col_refs


def test_de05_generated_plan_has_unique_ids():
    cat = _cat(decomposable=True)
    plan = _catalog_plan()
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = DecomposableExtractionRule()
    new_plan = rule.apply(plan, "n1", cat, oracle)
    ids = [n.id for n in new_plan.nodes]
    assert len(ids) == len(set(ids))   # all unique
    assert new_plan.output == "n1"     # output unchanged
