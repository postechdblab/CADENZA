"""
T-EV-14~15 — CadenzaEngine SCAN track_id injection tests.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pandas as pd
import pytest

from cadenza.catalog.catalog import CadenzaCatalog
from cadenza.common.constants import TRACK_ID_COL
from cadenza.common.logical import Plan, ScanNode
from cadenza.execution.engine import CadenzaEngine


def _empty_catalog() -> CadenzaCatalog:
    return CadenzaCatalog()


def _scan_plan(table: str = "docs") -> Plan:
    return Plan(nodes=[ScanNode(id="n0", table=table)], output="n0")


def _rm() -> MagicMock:
    return MagicMock(name="ResourceManager")


# ── T-EV-14 ───────────────────────────────────────────────────────────────────

def test_ev_14_scan_injects_track_id():
    """SCAN result automatically gets _cadenza_track_id when not present."""
    engine = CadenzaEngine(catalog=_empty_catalog(), rm=_rm())
    df = pd.DataFrame({"text": ["a", "b", "c"]})
    result = engine.execute(_scan_plan(), {"docs": df})

    assert TRACK_ID_COL in result.output.columns
    assert list(result.output[TRACK_ID_COL]) == [0, 1, 2]


def test_ev_14_scan_track_id_length_matches_rows():
    engine = CadenzaEngine(catalog=_empty_catalog(), rm=_rm())
    for n in [1, 5, 10]:
        df = pd.DataFrame({"x": range(n)})
        result = engine.execute(_scan_plan(), {"docs": df})
        assert len(result.output[TRACK_ID_COL]) == n


# ── T-EV-15 ───────────────────────────────────────────────────────────────────

def test_ev_15_scan_preserves_existing_track_id():
    """If _cadenza_track_id already exists in the table, it must NOT be overwritten."""
    engine = CadenzaEngine(catalog=_empty_catalog(), rm=_rm())
    custom_ids = [100, 200, 300]
    df = pd.DataFrame({"text": ["a", "b", "c"], TRACK_ID_COL: custom_ids})
    result = engine.execute(_scan_plan(), {"docs": df})

    assert list(result.output[TRACK_ID_COL]) == custom_ids


def test_ev_15_original_table_not_mutated():
    """The original table DataFrame must not be modified in-place."""
    engine = CadenzaEngine(catalog=_empty_catalog(), rm=_rm())
    df = pd.DataFrame({"text": ["a", "b"]})
    cols_before = set(df.columns)

    engine.execute(_scan_plan(), {"docs": df})

    assert set(df.columns) == cols_before, "Original DataFrame should not be mutated"
