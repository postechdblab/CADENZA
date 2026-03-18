"""
Shared fixtures for e2e tests.

Each orchestrator fixture wires together via CadenzaConfig:
  CadenzaConfig(logical=LogicalConfig(planning_model=MockLMAdapter))
  → CadenzaOrchestrator(catalog, config, rm)
  → (internally) LogicalPlanner + PhysicalPlanner + CadenzaEngine
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from cadenza.catalog.catalog import (
    CadenzaCatalog,
    ColumnSpec,
    LogicalOpSpec,
    PhysicalImplSpec,
)
from cadenza.common.config import CadenzaConfig, LogicalConfig
from cadenza.orchestrator import CadenzaOrchestrator

from tests.e2e.mock_lm import MockLMAdapter
from tests.e2e.mock_ops import MockBatteryFilter, MockJoinFilter, MockLabelMapper


# ── Catalog builder ────────────────────────────────────────────────────────────

def _make_catalog(op_name: str, op_obj: object, *, outputs=None) -> CadenzaCatalog:
    """Register one logical + physical spec into a fresh catalog."""
    catalog = CadenzaCatalog()
    catalog.register_logical(LogicalOpSpec(
        name=op_name,
        op_type="MAP",
        modality="text",
        category="ATTRIBUTIVE",
        description=f"e2e mock op {op_name}",
        bindings={"input": "string"},
        outputs=outputs or [],
    ))
    catalog.register_physical(PhysicalImplSpec(
        impl_id=f"{op_name}_impl",
        logical_name=op_name,
        backend="cascade",
        operator=op_obj,
    ))
    return catalog


# ── Orchestrator builder ───────────────────────────────────────────────────────

def _make_orchestrator(catalog: CadenzaCatalog, op_name: str) -> CadenzaOrchestrator:
    config = CadenzaConfig(
        logical=LogicalConfig(
            planning_model=MockLMAdapter(op_name),
            b_log=1,
            b_ref=0,
        ),
    )
    rm = MagicMock(name="rm")
    return CadenzaOrchestrator(catalog=catalog, config=config, rm=rm)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def filter_orch() -> CadenzaOrchestrator:
    catalog = _make_catalog("MockFilter", MockBatteryFilter())
    return _make_orchestrator(catalog, "MockFilter")


@pytest.fixture(scope="module")
def map_orch() -> CadenzaOrchestrator:
    catalog = _make_catalog(
        "MockMapper",
        MockLabelMapper(),
        outputs=[ColumnSpec(name="map_output", dtype="string")],
    )
    return _make_orchestrator(catalog, "MockMapper")


@pytest.fixture(scope="module")
def join_orch() -> CadenzaOrchestrator:
    catalog = _make_catalog("MockJoinFilter", MockJoinFilter())
    return _make_orchestrator(catalog, "MockJoinFilter")
