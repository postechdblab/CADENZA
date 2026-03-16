"""
T-E2E-01~02 — sem_filter end-to-end tests.

Uses MockBatteryFilter (keyword-based, no LLM at execution time) and
MockLMAdapter (returns a fixed Plan JSON) to run the full pipeline:
  LogicalPlanner → RuleEnumerator → PhysicalPlanner → CadenzaEngine.

Expected: rows with battery-complaint keywords are returned; others dropped.
Keywords triggering a PASS: "dead by", "drain", "dying", "40%"
"""
from __future__ import annotations

import pandas as pd
import pytest

# ── Test data ──────────────────────────────────────────────────────────────────

REVIEWS = pd.DataFrame({
    "id": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "title": [
        "Great phone!",
        "Disappointed",
        "Great camera",
        "Okay phone",
        "Battery drains",
        "Waste of money",
        "Perfect",
        "Hot device",
        "Battery anxiety",
        "Great... not",
    ],
    "body": [
        "Battery lasts two days. Highly recommend.",
        "Dead by 2PM. Unacceptable.",
        "Photos are crisp but delivery was late.",
        "Battery life is average, gets through the day.",
        "Watch percentage drop while browsing.",
        "Stopped working after 3 days.",
        "Absolutely flawless.",
        "120Hz smooth but becomes hand warmer after gaming.",
        "40% by noon with light usage.",
        "Battery dying in 3 hours.",
    ],
})

# Rows expected to pass the battery-complaint filter.
BATTERY_IDS = {2, 5, 9, 10}


# ── T-E2E-01: correct rows returned ───────────────────────────────────────────

def test_e2e_01_sem_filter_returns_battery_rows(filter_orch):
    filtered, stats = filter_orch.sem_filter(
        "keep reviews that complain about battery life",
        REVIEWS,
    )
    assert set(filtered["id"].tolist()) == BATTERY_IDS


# ── T-E2E-02: original schema preserved ───────────────────────────────────────

def test_e2e_02_sem_filter_preserves_schema(filter_orch):
    filtered, _ = filter_orch.sem_filter(
        "keep reviews that complain about battery life",
        REVIEWS,
    )
    for col in REVIEWS.columns:
        assert col in filtered.columns
