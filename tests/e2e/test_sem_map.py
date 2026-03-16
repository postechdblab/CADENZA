"""
T-E2E-03~04 — sem_map end-to-end tests.

Uses MockLabelMapper (keyword→label, no LLM at execution time) and
MockLMAdapter to run the full pipeline.

Expected: each review gets a category label via the "_category" suffix column.
"""
from __future__ import annotations

import pandas as pd
import pytest

# ── Test data ──────────────────────────────────────────────────────────────────

REVIEWS_MAP = pd.DataFrame({
    "id": [1, 2, 3, 4, 5],
    "text": [
        "app crashes every time I upload a photo",
        "love the new dark mode, easy on the eyes",
        "refund request ignored for weeks",
        "login is very slow, spins a minute",
        "Best productivity app this year",
    ],
})

EXPECTED_LABELS = {
    1: "Bug Report",
    2: "Praise",
    3: "Billing",
    4: "Performance",
    5: "Praise",
}


# ── T-E2E-03: all rows get correct labels ─────────────────────────────────────

def test_e2e_03_sem_map_correct_labels(map_orch):
    mapped, _ = map_orch.sem_map(
        "classify each review into a category",
        REVIEWS_MAP,
        suffix="_category",
    )
    result = dict(zip(mapped["id"], mapped["_category"]))
    assert result == EXPECTED_LABELS


# ── T-E2E-04: suffix column exists, originals preserved ───────────────────────

def test_e2e_04_sem_map_preserves_schema(map_orch):
    mapped, _ = map_orch.sem_map(
        "classify each review into a category",
        REVIEWS_MAP,
        suffix="_category",
    )
    assert "_category" in mapped.columns
    for col in REVIEWS_MAP.columns:
        assert col in mapped.columns
    assert len(mapped) == len(REVIEWS_MAP)
