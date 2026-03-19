"""
T-ERF-* — CadenzaEngine router_fns injection tests.
"""
from __future__ import annotations

import copy
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from cadenza.catalog.catalog import CadenzaCatalog, ColumnSpec, LogicalOpSpec, PhysicalImplSpec
from cadenza.catalog.physical_operator import (
    AlwaysStage,
    FnBackend,
    PhysicalOperator,
    ScoreStage,
)
from cadenza.common.logical import CatalogNode, Plan, ScanNode, TuneSpec
from cadenza.execution.engine import CadenzaEngine


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_stage_fn(out_val: str = "x") -> "Callable":
    def fn(df: pd.DataFrame) -> pd.DataFrame:
        return df.assign(out=out_val, score=0.9)
    return fn


def _make_two_stage_op(calls: list | None = None) -> PhysicalOperator:
    """PhysicalOperator with ScoreStage + AlwaysStage; appends to `calls` if given."""
    def stage_fn(df: pd.DataFrame) -> pd.DataFrame:
        if calls is not None:
            calls.append("stage_fn")
        return df.assign(out="x", score=0.9)

    return PhysicalOperator(stages=[
        ScoreStage(role="specialized", backend=FnBackend(fn=stage_fn), score_col="score"),
        AlwaysStage(role="general_purpose", backend=FnBackend(fn=stage_fn)),
    ])


def _make_catalog(op_name: str, op: PhysicalOperator) -> CadenzaCatalog:
    cat = CadenzaCatalog()
    cat.register_logical(LogicalOpSpec(
        name=op_name,
        op_type="MAP",
        modality="text",
        category="ATTRIBUTIVE",
        description="test op",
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


def _minimal_plan(op_name: str, tune: dict | None = None) -> Plan:
    return Plan(nodes=[
        ScanNode(id="n0", table="docs"),
        CatalogNode(
            id="n1",
            name=op_name,
            input="n0",
            output_prefix="op_",
            tune=tune or {
                "router_p0": TuneSpec(default=0.0, range=(-5.0, 5.0), value=0.0),
                "cascade_t0": TuneSpec(default=0.5, range=(0.0, 1.0), value=0.5),
            },
        ),
    ], output="n1")


def _small_tables() -> dict:
    df = pd.DataFrame({"id": [1, 2], "text": ["hello", "world"]})
    return {"docs": df}


def _mock_rm() -> MagicMock:
    return MagicMock(name="ResourceManager")


# ── T-ERF-01 ──────────────────────────────────────────────────────────────────

def test_erf_01_injected_router_fn_is_used():
    """router_fns={node_id: fn} → fn is called during execute."""
    router_calls: list[int] = []

    def custom_router(df: pd.DataFrame) -> np.ndarray:
        router_calls.append(len(df))
        return np.full(len(df), 0.8)  # route all to stage 0

    op = _make_two_stage_op()
    cat = _make_catalog("OpA", op)
    engine = CadenzaEngine(catalog=cat, rm=_mock_rm())
    plan = _minimal_plan("OpA")

    result = engine.execute(plan, _small_tables(), router_fns={"n1": custom_router})

    assert len(router_calls) == 1, "custom router_fn should have been called once"
    assert router_calls[0] == 2  # 2 rows in the table
    assert "op_out" in result.output.columns


# ── T-ERF-02 ──────────────────────────────────────────────────────────────────

def test_erf_02_router_fn_injection_does_not_mutate_catalog_op():
    """Injecting a router_fn must NOT change the shared catalog operator instance."""
    op = _make_two_stage_op()
    original_router_fn = op.router_fn  # _constant_router by default

    cat = _make_catalog("OpA", op)
    engine = CadenzaEngine(catalog=cat, rm=_mock_rm())
    plan = _minimal_plan("OpA")

    custom_router = lambda df: np.ones(len(df))
    engine.execute(plan, _small_tables(), router_fns={"n1": custom_router})

    # The catalog's op.router_fn must still be the original
    catalog_op = cat.get_operator("OpA")
    assert catalog_op.router_fn is original_router_fn, (
        "router_fn injection must not mutate the shared catalog PhysicalOperator"
    )


# ── T-ERF-03 ──────────────────────────────────────────────────────────────────

def test_erf_03_no_router_fns_uses_default_router():
    """router_fns=None → original op.router_fn is used (existing behaviour)."""
    router_calls: list[int] = []

    # Patch the op's default router to track calls
    def tracking_default_router(df: pd.DataFrame) -> np.ndarray:
        router_calls.append(len(df))
        return np.full(len(df), 0.5)

    op = _make_two_stage_op()
    op.router_fn = tracking_default_router   # replace default

    cat = _make_catalog("OpA", op)
    engine = CadenzaEngine(catalog=cat, rm=_mock_rm())
    plan = _minimal_plan("OpA")

    # Execute without router_fns
    result = engine.execute(plan, _small_tables())

    assert len(router_calls) == 1
    assert "op_out" in result.output.columns


def test_erf_03_router_fns_none_and_router_fns_empty_dict_same_as_default():
    """router_fns={} or None both fall back to the original operator router_fn."""
    op = _make_two_stage_op()
    cat = _make_catalog("OpA", op)
    engine = CadenzaEngine(catalog=cat, rm=_mock_rm())
    plan = _minimal_plan("OpA")
    tables = _small_tables()

    result_none = engine.execute(plan, tables, router_fns=None)
    result_empty = engine.execute(plan, tables, router_fns={})

    assert list(result_none.output["op_out"]) == list(result_empty.output["op_out"])
