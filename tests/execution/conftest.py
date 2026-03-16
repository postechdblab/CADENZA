"""
Shared fixtures for execution engine tests.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

import pandas as pd
import pytest

from cadenza.catalog.catalog import (
    CadenzaCatalog,
    ColumnSpec,
    LogicalOpSpec,
    PhysicalImplSpec,
)


# ── Data fixtures ─────────────────────────────────────────────────────────────

@pytest.fixture
def tiny_df() -> pd.DataFrame:
    return pd.DataFrame({
        "id":    [1, 2, 3],
        "text":  ["Hello world", "foo bar", "baz"],
        "score": [0.3, 0.7, 0.9],
    })


@pytest.fixture
def tiny_tables(tiny_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    return {"docs": tiny_df}


@pytest.fixture
def cat_df() -> pd.DataFrame:
    """DataFrame with a category column for REDUCE tests."""
    return pd.DataFrame({
        "cat":   ["A", "A", "B"],
        "text":  ["Hello world", "foo bar", "baz"],
        "score": [0.3, 0.7, 0.9],
    })


# ── Mock operator helpers ─────────────────────────────────────────────────────

class _MockMapOp:
    """MAP operator: adds 'out' = 'x' column. Captures params for inspection."""

    op_type = "MAP"

    def __init__(self) -> None:
        self.captured_params: List[Dict[str, Any]] = []
        self.received_dfs: List[pd.DataFrame] = []

    def execute(
        self, df: pd.DataFrame, params: Dict[str, Any], rm: Any
    ):
        self.captured_params.append(params)
        self.received_dfs.append(df.copy())
        out = df.assign(out="x")
        return out, None


class _MockFlatMapOp:
    """FLAT_MAP operator: duplicates each row with out='a_i' / 'b_i'."""

    op_type = "FLAT_MAP"

    def __init__(self) -> None:
        self.captured_params: List[Dict[str, Any]] = []

    def execute(
        self, df: pd.DataFrame, params: Dict[str, Any], rm: Any
    ):
        self.captured_params.append(params)
        rows = []
        for i, row in df.iterrows():
            rows.append({**row.to_dict(), "out": f"a_{i}"})
            rows.append({**row.to_dict(), "out": f"b_{i}"})
        return pd.DataFrame(rows).reset_index(drop=True), None


def _make_catalog(
    name: str,
    op: Any,
    *,
    extra: Optional[Dict[str, Any]] = None,
) -> CadenzaCatalog:
    """Create a minimal CadenzaCatalog with one operator registered (logical + physical)."""
    catalog = CadenzaCatalog()
    op_type = getattr(op, "op_type", "MAP")
    catalog.register_logical(LogicalOpSpec(
        name=name,
        op_type=op_type,
        modality="text",
        category="ATTRIBUTIVE",
        description=f"mock op {name}",
        bindings={"input": "string"},
        outputs=[ColumnSpec(name="out", dtype="string")],
    ))
    impl = PhysicalImplSpec(
        impl_id=f"{name}_impl",
        logical_name=name,
        backend="cascade",
        operator=op,
        **(extra or {}),
    )
    catalog.register_physical(impl)
    return catalog


@pytest.fixture
def mock_map_op() -> _MockMapOp:
    return _MockMapOp()


@pytest.fixture
def mock_flat_map_op() -> _MockFlatMapOp:
    return _MockFlatMapOp()


@pytest.fixture
def mock_catalog(mock_map_op: _MockMapOp) -> CadenzaCatalog:
    """Catalog with MockOp registered (MAP)."""
    return _make_catalog("MockOp", mock_map_op)


@pytest.fixture
def mock_rm() -> MagicMock:
    """Stub ResourceManager (CATALOG tests need rm != None)."""
    return MagicMock(name="ResourceManager")
