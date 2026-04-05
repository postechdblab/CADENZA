"""
T-PPC-* — PhysicalPlanCompiler tests.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from cadenza.catalog.catalog import CadenzaCatalog, ColumnSpec, LogicalOpSpec, PhysicalImplSpec
from cadenza.catalog.physical_operator import (
    AlwaysStage,
    FnBackend,
    PhysicalOperator,
    ScoreStage,
    _constant_router,
)
from cadenza.common.logical import CatalogNode, FilterNode, MapNode, Plan, ScanNode, TuneSpec
from cadenza.planner.physical.compiler import PhysicalPlanCompiler
from cadenza.planner.physical.config import PhysicalConfig


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _identity_fn(df: pd.DataFrame) -> pd.DataFrame:
    """Stage backend: adds a constant 'out' column."""
    return df.assign(out="x", score=0.9)


def _make_op(n_routable: int = 2) -> PhysicalOperator:
    """Create a PhysicalOperator with n_routable stages (ScoreStages + last AlwaysStage)."""
    if n_routable == 1:
        return PhysicalOperator(stages=[
            AlwaysStage(role="general_purpose", backend=FnBackend(fn=_identity_fn)),
        ])
    stages = []
    for i in range(n_routable - 1):
        stages.append(ScoreStage(
            role="specialized",
            backend=FnBackend(fn=_identity_fn),
            score_col="score",
        ))
    stages.append(AlwaysStage(role="general_purpose", backend=FnBackend(fn=_identity_fn)))
    return PhysicalOperator(stages=stages)


def _make_catalog(op_name: str, op: PhysicalOperator) -> CadenzaCatalog:
    cat = CadenzaCatalog()
    cat.register_logical(LogicalOpSpec(
        name=op_name,
        op_type="MAP",
        modality="text",
        category="ATTRIBUTIVE",
        description=f"test op {op_name}",
        bindings={"input": "string"},
        outputs=[ColumnSpec(name="out", dtype="string")],
    ))
    cat.register_physical(PhysicalImplSpec(
        impl_id=f"{op_name}_impl",
        logical_name=op_name,
        backend="cascade",
        operator=op,
    ))
    return cat


def _plan(*nodes, output: str) -> Plan:
    return Plan(nodes=list(nodes), output=output)


# ── T-PPC-01 ──────────────────────────────────────────────────────────────────

def test_ppc_01_catalog_node_tune_filled_with_param_space():
    """CATALOG node with 2-stage op gets router_p0 + cascade_t0 TuneSpec entries."""
    op = _make_op(n_routable=2)
    cat = _make_catalog("TwoStageOp", op)
    compiler = PhysicalPlanCompiler(
        config=PhysicalConfig(router_strategy="random"),
        catalog=cat,
    )
    plan = _plan(
        ScanNode(id="n0", table="docs"),
        CatalogNode(id="n1", name="TwoStageOp", input="n0", output_prefix="op_"),
        output="n1",
    )
    pp = compiler.compile_plan(plan)
    tuned_node = next(n for n in pp.plan.nodes if n.id == "n1")

    assert "router_p0" in tuned_node.tune, "router_p0 TuneSpec missing"
    assert "cascade_t0" in tuned_node.tune, "cascade_t0 TuneSpec missing"

    rp = tuned_node.tune["router_p0"]
    assert isinstance(rp, TuneSpec)
    assert rp.range == (-5.0, 5.0)
    assert rp.default == pytest.approx(0.0)   # mid of (-5, 5)

    ct = tuned_node.tune["cascade_t0"]
    assert isinstance(ct, TuneSpec)
    assert ct.range == (0.0, 1.0)
    assert ct.default == pytest.approx(0.5)   # mid of (0, 1)


def test_ppc_01_existing_tune_preserved():
    """Pre-existing tune entries are NOT overwritten by compile_plan."""
    op = _make_op(n_routable=2)
    cat = _make_catalog("TwoStageOp", op)
    compiler = PhysicalPlanCompiler(
        config=PhysicalConfig(router_strategy="random"),
        catalog=cat,
    )
    pre_tune = {"router_p0": TuneSpec(default=1.0, range=(-5.0, 5.0))}
    plan = _plan(
        ScanNode(id="n0", table="docs"),
        CatalogNode(id="n1", name="TwoStageOp", input="n0", tune=pre_tune, output_prefix="op_"),
        output="n1",
    )
    pp = compiler.compile_plan(plan)
    tuned_node = next(n for n in pp.plan.nodes if n.id == "n1")
    # Pre-existing entry should be unchanged
    assert tuned_node.tune["router_p0"].default == 1.0


# ── T-PPC-02 ──────────────────────────────────────────────────────────────────

def test_ppc_02_single_routable_stage_uses_constant_router():
    """Single routable stage → router_fn = _constant_router (no LLM needed)."""
    from cadenza.catalog.physical_operator import _constant_router

    op = _make_op(n_routable=1)
    cat = _make_catalog("SingleStageOp", op)
    mock_lm = MagicMock()
    compiler = PhysicalPlanCompiler(
        config=PhysicalConfig(router_strategy="generative", planning_lm=mock_lm),
        catalog=cat,
    )
    plan = _plan(
        ScanNode(id="n0", table="docs"),
        CatalogNode(id="n1", name="SingleStageOp", input="n0", output_prefix="op_"),
        output="n1",
    )
    pp = compiler.compile_plan(plan)
    # No LLM call should have been made
    mock_lm.complete.assert_not_called()
    # _constant_router is used (stored in router_fns)
    assert pp.router_fns.get("n1") is _constant_router


# ── T-PPC-03 ──────────────────────────────────────────────────────────────────

def test_ppc_03_multi_stage_generative_calls_create_generative():
    """Multiple routable stages + generative strategy → create_generative called."""
    op = _make_op(n_routable=2)
    cat = _make_catalog("TwoStageOp", op)
    mock_lm = MagicMock()
    sentinel_fn = lambda df: __import__("numpy").ones(len(df))

    with patch(
        "cadenza.planner.physical.compiler.RouterFactory.create_generative",
        return_value=sentinel_fn,
    ) as mock_gen:
        compiler = PhysicalPlanCompiler(
            config=PhysicalConfig(router_strategy="generative", planning_lm=mock_lm),
            catalog=cat,
        )
        plan = _plan(
            ScanNode(id="n0", table="docs"),
            CatalogNode(id="n1", name="TwoStageOp", input="n0", output_prefix="op_"),
            output="n1",
        )
        pp = compiler.compile_plan(plan)

    mock_gen.assert_called_once()
    assert pp.router_fns.get("n1") is sentinel_fn


# ── T-PPC-04 ──────────────────────────────────────────────────────────────────

def test_ppc_04_random_strategy_uses_create_random():
    """router_strategy='random' → create_random() used, not create_generative()."""
    op = _make_op(n_routable=2)
    cat = _make_catalog("TwoStageOp", op)
    sentinel_fn = lambda df: __import__("numpy").zeros(len(df))

    with patch(
        "cadenza.planner.physical.compiler.RouterFactory.create_random",
        return_value=sentinel_fn,
    ) as mock_rand, patch(
        "cadenza.planner.physical.compiler.RouterFactory.create_generative"
    ) as mock_gen:
        compiler = PhysicalPlanCompiler(
            config=PhysicalConfig(router_strategy="random"),
            catalog=cat,
        )
        plan = _plan(
            ScanNode(id="n0", table="docs"),
            CatalogNode(id="n1", name="TwoStageOp", input="n0", output_prefix="op_"),
            output="n1",
        )
        pp = compiler.compile_plan(plan)

    mock_rand.assert_called_once()
    mock_gen.assert_not_called()
    assert pp.router_fns.get("n1") is sentinel_fn


def test_ppc_04_no_planning_lm_falls_back_to_random():
    """planning_lm=None → create_random() used even if strategy is 'generative'."""
    op = _make_op(n_routable=2)
    cat = _make_catalog("TwoStageOp", op)

    with patch(
        "cadenza.planner.physical.compiler.RouterFactory.create_random",
        return_value=lambda df: __import__("numpy").zeros(len(df)),
    ) as mock_rand, patch(
        "cadenza.planner.physical.compiler.RouterFactory.create_generative"
    ) as mock_gen:
        compiler = PhysicalPlanCompiler(
            config=PhysicalConfig(router_strategy="generative", planning_lm=None),
            catalog=cat,
        )
        plan = _plan(
            ScanNode(id="n0", table="docs"),
            CatalogNode(id="n1", name="TwoStageOp", input="n0", output_prefix="op_"),
            output="n1",
        )
        compiler.compile_plan(plan)

    mock_rand.assert_called_once()
    mock_gen.assert_not_called()


# ── T-PPC-05 ──────────────────────────────────────────────────────────────────

def test_ppc_05_same_op_multiple_nodes_router_synthesized_once():
    """Two CATALOG nodes with identical op_name → router compiled once."""
    op = _make_op(n_routable=2)
    cat = _make_catalog("TwoStageOp", op)
    call_count = {"n": 0}
    sentinel = lambda df: __import__("numpy").ones(len(df))

    def counting_create_random(op_name=""):
        call_count["n"] += 1
        return sentinel

    with patch(
        "cadenza.planner.physical.compiler.RouterFactory.create_random",
        side_effect=counting_create_random,
    ):
        compiler = PhysicalPlanCompiler(
            config=PhysicalConfig(router_strategy="random"),
            catalog=cat,
        )
        plan = _plan(
            ScanNode(id="n0", table="docs"),
            CatalogNode(id="n1", name="TwoStageOp", input="n0", output_prefix="a_"),
            CatalogNode(id="n2", name="TwoStageOp", input="n1", output_prefix="b_"),
            output="n2",
        )
        pp = compiler.compile_plan(plan)

    assert call_count["n"] == 1, "Router should be synthesized once and reused"
    # Both nodes share the same router_fn object
    assert pp.router_fns["n1"] is pp.router_fns["n2"]


# ── T-PPC-06 ──────────────────────────────────────────────────────────────────

def test_ppc_06_non_catalog_nodes_untouched():
    """Non-CATALOG nodes pass through: tune empty, not in router_fns."""
    op = _make_op(n_routable=2)
    cat = _make_catalog("TwoStageOp", op)
    compiler = PhysicalPlanCompiler(
        config=PhysicalConfig(router_strategy="random"),
        catalog=cat,
    )
    plan = _plan(
        ScanNode(id="n0", table="docs"),
        FilterNode(id="n1", input="n0", where={"fn": "gt", "args": [{"col": "score"}, 0.5]}),
        CatalogNode(id="n2", name="TwoStageOp", input="n1", output_prefix="op_"),
        output="n2",
    )
    pp = compiler.compile_plan(plan)

    # Non-CATALOG nodes must not appear in router_fns
    assert "n0" not in pp.router_fns
    assert "n1" not in pp.router_fns
    # CATALOG node IS included
    assert "n2" in pp.router_fns

    # CatalogNode has tune (may be populated by compiler), but non-CATALOG nodes don't
    catalog_node = next(n for n in pp.plan.nodes if n.id == "n2")
    assert "router_p0" in catalog_node.tune or "cascade_t0" in catalog_node.tune


# ── T-PPC-09: Router cache — same operator reuses cached router ─────────────

def test_ppc_09_router_cache_same_operator():
    """Two plans using the same operator should synthesize the router only once."""
    op = PhysicalOperator(
        stages=[AlwaysStage(role="gp", backend=FnBackend(fn=_identity_fn))],
        op_type="MAP",
    )
    cat = _make_catalog("TestOp", op)
    config = PhysicalConfig(router_strategy="random")
    compiler = PhysicalPlanCompiler(config=config, catalog=cat)

    plan_a = Plan(nodes=[
        ScanNode(id="s", table="t"),
        CatalogNode(id="c", name="TestOp", input="s", output_prefix="a_",
                    params={"query": "hello"}),
    ], output="c")

    plan_b = Plan(nodes=[
        ScanNode(id="s", table="t"),
        CatalogNode(id="c", name="TestOp", input="s", output_prefix="b_",
                    params={"query": "world"}),
    ], output="c")

    pp_a = compiler.compile_plan(plan_a)
    pp_b = compiler.compile_plan(plan_b)

    # Both should use the same cached router (keyed by op_name, not params)
    assert pp_a.router_fns["c"] is pp_b.router_fns["c"]
    assert len(compiler._router_cache) == 1


# ── T-PPC-10: _build_data_contract binary vs unary ───────────────────────────

def _make_compiler_with_logical(op_name: str, bindings: dict) -> PhysicalPlanCompiler:
    """Helper: compiler whose catalog has a LogicalOpSpec with given bindings."""
    op = _make_op(n_routable=2)
    cat = CadenzaCatalog()
    cat.register_logical(LogicalOpSpec(
        name=op_name,
        op_type="MAP",
        modality="text",
        category="ASSOCIATIVE",
        description=f"test op {op_name}",
        bindings=bindings,
        outputs=[ColumnSpec(name="out", dtype="string")],
    ))
    cat.register_physical(PhysicalImplSpec(
        impl_id=f"{op_name}_impl",
        logical_name=op_name,
        backend="cascade",
        operator=op,
    ))
    return PhysicalPlanCompiler(
        config=PhysicalConfig(router_strategy="random"),
        catalog=cat,
    )


def test_ppc_10_data_contract_binary_includes_pair_hint():
    """Binary operator (2 bindings) data contract includes relationship guidance."""
    compiler = _make_compiler_with_logical(
        "OpTextNLI", bindings={"left": "string", "right": "string"},
    )
    contract = compiler._build_data_contract("OpTextNLI")
    assert "left" in contract
    assert "right" in contract
    # Must signal that this is a pair operator
    low = contract.lower()
    assert "pair" in low or "relationship" in low, (
        f"Binary data contract should mention pair/relationship, got:\n{contract}"
    )


def test_ppc_10_data_contract_unary_no_pair_hint():
    """Unary operator (1 binding) data contract does NOT include pair hint."""
    compiler = _make_compiler_with_logical(
        "OpTextCls", bindings={"input": "string"},
    )
    contract = compiler._build_data_contract("OpTextCls")
    assert "input" in contract
    low = contract.lower()
    assert "pair" not in low and "relationship" not in low, (
        f"Unary data contract should NOT mention pair/relationship, got:\n{contract}"
    )
