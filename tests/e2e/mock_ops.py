"""
tests/e2e/mock_ops.py
─────────────────────
Duck-typed mock physical operators for e2e tests.

All operators use FnBackend logic (pure Python, no ML model).
They expose the minimal interface CadenzaEngine and PhysicalPlanCompiler need:
  - op_type  : "MAP"
  - stages   : list with one non-EnrichmentStage entry → routing skipped
  - param_space : {} → BO skipped (no tunable params)
  - execute(df, params, rm) -> (pd.DataFrame, err)
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd

from cadenza.common.constants import TRACK_ID_COL

# ── Internal map output column name (must match orchestrator._INTERNAL_MAP_COL) ─
_MAP_OUTPUT_COL = "map_output"


# ── Minimal stage stub (not EnrichmentStage → counts as routable) ─────────────

class _FakeStage:
    """Placeholder stage so PhysicalPlanCompiler counts stages correctly.

    len(routable) == 1 → routing unnecessary → _constant_router used,
    no LLM call for router synthesis.
    """
    role = "symbolic"


# ── MockBatteryFilter ──────────────────────────────────────────────────────────

_BATTERY_KEYWORDS = ["dead by", "drain", "dying", "40%"]


class MockBatteryFilter:
    """Filters rows whose text content contains battery-complaint keywords.

    Expected PASS rows (from REVIEWS test data):
      id=2  "Dead by 2PM"               → "dead by"
      id=5  "Battery drains"            → "drain"
      id=9  "40% by noon"               → "40%"
      id=10 "Battery dying in 3 hours"  → "dying"
    """
    op_type = "MAP"
    stages = [_FakeStage()]
    param_space: Dict[str, Any] = {}

    def execute(
        self, df: pd.DataFrame, params: Dict[str, Any], rm: Any
    ):
        non_id_cols = [c for c in df.columns if c != TRACK_ID_COL]
        mask = pd.Series(False, index=df.index)
        for col in non_id_cols:
            try:
                s = df[col].astype(str).str.lower()
                for kw in _BATTERY_KEYWORDS:
                    mask = mask | s.str.contains(kw, na=False, regex=False)
            except Exception:
                pass
        return df[mask].reset_index(drop=True), None


# ── MockLabelMapper ────────────────────────────────────────────────────────────

_LABEL_MAP = {
    "crash": "Bug Report",
    "dark mode": "Praise",
    "refund": "Billing",
    "slow": "Performance",
    "best": "Praise",
}


class MockLabelMapper:
    """Adds a 'map_output' column with category labels based on keyword matching.

    Label map:
      "crash"     → "Bug Report"
      "dark mode" → "Praise"
      "refund"    → "Billing"
      "slow"      → "Performance"
      "best"      → "Praise"
    """
    op_type = "MAP"
    stages = [_FakeStage()]
    param_space: Dict[str, Any] = {}

    def execute(
        self, df: pd.DataFrame, params: Dict[str, Any], rm: Any
    ):
        non_id_cols = [c for c in df.columns if c != TRACK_ID_COL]

        def classify(row: pd.Series) -> str:
            combined = " ".join(str(row[c]) for c in non_id_cols if c in row.index).lower()
            for kw, label in _LABEL_MAP.items():
                if kw in combined:
                    return label
            return "Unknown"

        result = df.copy()
        result[_MAP_OUTPUT_COL] = result.apply(classify, axis=1)
        return result, None


# ── MockJoinFilter ─────────────────────────────────────────────────────────────

_JOIN_KEYWORDS = ["login", "dark", "camera"]


class MockJoinFilter:
    """Filters cartesian product rows where both texts share a topic keyword.

    Matches if any keyword from _JOIN_KEYWORDS appears ≥2 times in the
    combined text of all non-ID columns of the row (i.e. both sides share it).

    Expected matches (APP_REVIEWS × WEB_TICKETS test data):
      (101, 201): "Login button broken" + "Login page not working" → "login" ×2
      (102, 202): "love the dark mode"  + "asking for dark mode"   → "dark" ×2
      (103, 203): "crashes when camera" + "Camera permission error" → "camera" ×2
    """
    op_type = "MAP"
    stages = [_FakeStage()]
    param_space: Dict[str, Any] = {}

    def execute(
        self, df: pd.DataFrame, params: Dict[str, Any], rm: Any
    ):
        non_id_cols = [c for c in df.columns if c != TRACK_ID_COL]

        def is_related(row: pd.Series) -> bool:
            combined = " ".join(str(row[c]) for c in non_id_cols if c in row.index).lower()
            return any(combined.count(kw) >= 2 for kw in _JOIN_KEYWORDS)

        mask = df.apply(is_related, axis=1)
        return df[mask].reset_index(drop=True), None
