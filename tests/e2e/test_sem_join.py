"""
T-E2E-05~06 — sem_join end-to-end tests.

Uses MockJoinFilter (keyword-overlap detection, no LLM at execution time).
Runs the full pipeline on a 4×3 cartesian product.

Expected matches (shared topic keyword appears ≥2 times in combined texts):
  (101, 201): "login button broken"   + "login page not working"   → "login"
  (102, 202): "love the dark mode"    + "asking for dark mode"     → "dark"
  (103, 203): "crashes when camera"   + "camera permission error"  → "camera"
"""
from __future__ import annotations

import pandas as pd
import pytest

# ── Test data ──────────────────────────────────────────────────────────────────

APP_REVIEWS = pd.DataFrame({
    "id": [101, 102, 103, 104],
    "review": [
        "Login button broken after update.",
        "Beautiful UI, love the dark mode.",
        "App crashes when opening camera.",
        "Smooth experience, very fast.",
    ],
})

WEB_TICKETS = pd.DataFrame({
    "id": [201, 202, 203],
    "ticket": [
        "Login page is not working.",
        "User asking for dark mode feature.",
        "Camera permission error reported.",
    ],
})

EXPECTED_PAIRS = {(101, 201), (102, 202), (103, 203)}


# ── T-E2E-05: correct pairs matched ───────────────────────────────────────────

def test_e2e_05_sem_join_correct_matches(join_orch):
    joined, _ = join_orch.sem_join(
        APP_REVIEWS,
        WEB_TICKETS,
        "match app reviews with related web tickets",
        left_on_map={"review": "review"},
        right_on_map={"ticket": "ticket"},
    )
    pairs = set(zip(joined["id:left"], joined["id:right"]))
    assert pairs == EXPECTED_PAIRS


# ── T-E2E-06: result has :left/:right suffix columns ─────────────────────────

def test_e2e_06_sem_join_has_suffix_columns(join_orch):
    joined, _ = join_orch.sem_join(
        APP_REVIEWS,
        WEB_TICKETS,
        "match app reviews with related web tickets",
        left_on_map={"review": "review"},
        right_on_map={"ticket": "ticket"},
    )
    assert "id:left" in joined.columns
    assert "id:right" in joined.columns
    assert len(joined) == len(EXPECTED_PAIRS)
