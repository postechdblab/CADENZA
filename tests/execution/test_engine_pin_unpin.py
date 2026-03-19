"""Tests for engine pin/unpin lifecycle (Task 4)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List
from unittest.mock import MagicMock

import pandas as pd
import pytest

from cadenza.catalog.catalog import CadenzaCatalog, ColumnSpec, LogicalOpSpec, PhysicalImplSpec
from cadenza.catalog.physical_operator import ResourceBackend
from cadenza.common.logical import CatalogNode, Plan, ScanNode
from cadenza.execution.engine import CadenzaEngine
from cadenza.resource.gpu_cache import GpuCacheManager


# ---------------------------------------------------------------------------
# Mock operator with stages that have ResourceBackend
# ---------------------------------------------------------------------------


class _FakeStage:
    def __init__(self, backend: Any) -> None:
        self.backend = backend


class _MockOpWithStages:
    """MAP operator with stages attribute for pin/unpin testing."""
    op_type = "MAP"

    def __init__(self, specs: List[str]) -> None:
        self.stages = [_FakeStage(ResourceBackend(spec=s)) for s in specs]

    def execute(self, df: pd.DataFrame, params: Dict[str, Any], rm: Any):
        return df.assign(out="x"), None


class _MockOpNoStages:
    """MAP operator without stages attribute."""
    op_type = "MAP"

    def execute(self, df: pd.DataFrame, params: Dict[str, Any], rm: Any):
        return df.assign(out="x"), None


class _FailingOp:
    """MAP operator that raises during execution."""
    op_type = "MAP"

    def __init__(self, specs: List[str]) -> None:
        self.stages = [_FakeStage(ResourceBackend(spec=s)) for s in specs]

    def execute(self, df: pd.DataFrame, params: Dict[str, Any], rm: Any):
        raise RuntimeError("boom")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_catalog(name: str, op: Any) -> CadenzaCatalog:
    catalog = CadenzaCatalog()
    catalog.register_logical(LogicalOpSpec(
        name=name,
        op_type=getattr(op, "op_type", "MAP"),
        modality="text",
        category="ATTRIBUTIVE",
        description=f"mock {name}",
        bindings={"input": "string"},
        outputs=[ColumnSpec(name="out", dtype="string")],
    ))
    catalog.register_physical(PhysicalImplSpec(
        impl_id=f"{name}_impl",
        logical_name=name,
        backend="cascade",
        operator=op,
    ))
    return catalog


def _simple_plan(op_name: str) -> Plan:
    return Plan(nodes=[
        ScanNode(id="n0", table="data"),
        CatalogNode(id="n1", name=op_name, input="n0", output_prefix="op_"),
    ], output="n1")


@pytest.fixture
def tables() -> Dict[str, pd.DataFrame]:
    return {"data": pd.DataFrame({"id": [1], "text": ["hello"]})}


# ---------------------------------------------------------------------------
# Tracking cache manager
# ---------------------------------------------------------------------------


class TrackingCacheMgr:
    """Tracks pin/unpin calls for assertion."""

    def __init__(self) -> None:
        self.pinned: List[str] = []
        self.unpinned: List[str] = []

    def pin(self, name: str) -> None:
        self.pinned.append(name)

    def unpin(self, name: str) -> None:
        self.unpinned.append(name)

    def validate_plan_fits(self, specs, device) -> None:
        pass


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestEnginePinUnpin:

    def test_pins_resource_backend_specs(self, tables):
        """Execute pins ResourceBackend specs from CATALOG nodes."""
        op = _MockOpWithStages(["model_a", "model_b"])
        catalog = _make_catalog("TestOp", op)
        tracker = TrackingCacheMgr()

        rm = MagicMock()
        rm._gpu_cache = tracker

        engine = CadenzaEngine(catalog=catalog, rm=rm)
        engine.execute(_simple_plan("TestOp"), tables)

        assert set(tracker.pinned) == {"model_a", "model_b"}
        assert set(tracker.unpinned) == {"model_a", "model_b"}

    def test_unpins_on_error(self, tables):
        """Even if execution fails, unpin is called."""
        op = _FailingOp(["model_x"])
        catalog = _make_catalog("FailOp", op)
        tracker = TrackingCacheMgr()

        rm = MagicMock()
        rm._gpu_cache = tracker

        engine = CadenzaEngine(catalog=catalog, rm=rm)
        with pytest.raises(RuntimeError, match="boom"):
            engine.execute(_simple_plan("FailOp"), tables)

        assert "model_x" in tracker.pinned
        assert "model_x" in tracker.unpinned

    def test_no_rm_skips_pinning(self, tables):
        """rm=None skips pinning entirely (no CATALOG nodes in plan)."""
        # Use a plan with no CATALOG nodes to avoid rm=None validation error
        plan = Plan(nodes=[ScanNode(id="n0", table="data")], output="n0")
        catalog = CadenzaCatalog()
        engine = CadenzaEngine(catalog=catalog, rm=None)
        result = engine.execute(plan, tables)
        assert len(result.output) == 1  # just the scan

    def test_no_gpu_cache_attr_skips_pinning(self, tables):
        """If rm has no _gpu_cache, pinning is skipped."""
        op = _MockOpWithStages(["model_a"])
        catalog = _make_catalog("TestOp", op)

        rm = MagicMock(spec=[])  # empty spec = no attributes
        rm._gpu_cache = None

        engine = CadenzaEngine(catalog=catalog, rm=rm)
        # Should not crash
        engine.execute(_simple_plan("TestOp"), tables)

    def test_operator_without_stages_no_pins(self, tables):
        """Operators without stages attribute produce no pins."""
        op = _MockOpNoStages()
        catalog = _make_catalog("NoStageOp", op)
        tracker = TrackingCacheMgr()

        rm = MagicMock()
        rm._gpu_cache = tracker

        engine = CadenzaEngine(catalog=catalog, rm=rm)
        engine.execute(_simple_plan("NoStageOp"), tables)

        assert tracker.pinned == []
        assert tracker.unpinned == []

    def test_pin_count_matches_unpin_count(self, tables):
        """Number of pins equals number of unpins for each spec."""
        op = _MockOpWithStages(["m1", "m2", "m3"])
        catalog = _make_catalog("MultiOp", op)
        tracker = TrackingCacheMgr()

        rm = MagicMock()
        rm._gpu_cache = tracker

        engine = CadenzaEngine(catalog=catalog, rm=rm)
        engine.execute(_simple_plan("MultiOp"), tables)

        assert len(tracker.pinned) == len(tracker.unpinned)
        assert set(tracker.pinned) == set(tracker.unpinned)
