"""Unit tests for OpImagePairMatch.

Covers: factory structure, Stage 0 (CLIP sim) pre/post, Stage 1 (LLM judge)
prepare/post, and the LogicalOpSpec catalog registration.

No real models are loaded — we synthesize DataFrames that mimic the raw
output of each stage.
"""
from __future__ import annotations

import pandas as pd

from cadenza.catalog.operators.image.op_image_pair_match import (
    _gp_post,
    _parse_score,
    _gp_prepare,
    _spec_post,
    _spec_prepare,
    make_op_image_pair_match,
)
from cadenza.catalog.physical_operator import (
    AlwaysStage,
    PhysicalOperator,
    ScoreStage,
)


# ── Factory / structure ──────────────────────────────────────────────────────


def test_factory_returns_map_op_with_two_stages():
    op = make_op_image_pair_match()
    assert isinstance(op, PhysicalOperator)
    assert op.op_type == "MAP"
    assert len(op.stages) == 2
    assert isinstance(op.stages[0], ScoreStage)
    assert isinstance(op.stages[1], AlwaysStage)


def test_factory_stage_roles():
    op = make_op_image_pair_match()
    assert op.stages[0].role == "specialized"
    assert op.stages[1].role == "general_purpose"


def test_factory_param_space_has_cascade_and_router():
    op = make_op_image_pair_match()
    names = set(op.param_space.keys())
    # ScoreStage publishes a cascade threshold so BO can decide when to
    # fall back to the LLM judge. The router decides where each row starts.
    assert any(n.startswith("cascade_t") for n in names)
    assert any(n.startswith("router_p") for n in names)


# ── Stage 0 (specialized) ────────────────────────────────────────────────────


def test_spec_prepare_renames_left_right_to_image1_image2():
    df = pd.DataFrame({"left": ["A", "B"], "right": ["C", "D"]})
    out = _spec_prepare(df)
    assert list(out["image1"]) == ["A", "B"]
    assert list(out["image2"]) == ["C", "D"]
    # Original columns preserved (other operators may still need them).
    assert "left" in out.columns and "right" in out.columns


def test_spec_post_populates_match_and_score():
    raw = pd.DataFrame({"score": [0.9, 0.3, 0.55]})
    result = pd.DataFrame(index=[0, 1, 2])
    out = _spec_post(raw, result)
    assert list(out["score"]) == [0.9, 0.3, 0.55]
    # Neutral 0.5 threshold for the placeholder match column; cascade_t is
    # what BO actually tunes.
    assert list(out["match"]) == [True, False, True]


def test_spec_post_reads_cascade_t0_from_attrs():
    """Regression test for Codex's High finding — ``match`` MUST track the
    BO-tuned cascade_t0 threshold, not a hard-coded 0.5. Otherwise rows
    accepted by the cascade at a lower threshold get stamped match=False
    and a downstream FILTER on ``match`` silently drops them."""
    raw = pd.DataFrame({"score": [0.2, 0.4, 0.6, 0.9]})
    result = pd.DataFrame(index=raw.index)
    # Simulate BO picking a lower threshold than the default 0.5.
    result.attrs["_params"] = {"cascade_t0": 0.3}
    out = _spec_post(raw, result)
    assert list(out["match"]) == [False, True, True, True]
    # And a higher threshold.
    result2 = pd.DataFrame(index=raw.index)
    result2.attrs["_params"] = {"cascade_t0": 0.7}
    out2 = _spec_post(raw, result2)
    assert list(out2["match"]) == [False, False, False, True]


def test_spec_post_defaults_to_0_5_without_params():
    """When attrs is missing (unit-test path / direct invocation), the
    0.5 default keeps the operator usable standalone."""
    raw = pd.DataFrame({"score": [0.4, 0.6]})
    result = pd.DataFrame(index=raw.index)
    out = _spec_post(raw, result)
    assert list(out["match"]) == [False, True]


def test_spec_post_tolerates_missing_or_bad_scores():
    raw = pd.DataFrame({"score": [None, "nope", float("nan")]})
    result = pd.DataFrame(index=[0, 1, 2])
    out = _spec_post(raw, result)
    # None / bad → coerced to 0.0 → below the 0.5 cut → match False.
    assert all(v == 0.0 or v != v for v in out["score"])  # 0.0 or nan


# ── Stage 1 (general_purpose) ────────────────────────────────────────────────


def test_gp_prepare_populates_pair_prompt_and_image_slots():
    df = pd.DataFrame({
        "left": ["L1", "L2"],
        "right": ["R1", "R2"],
        "condition": ["same color and brand"] * 2,
    })
    out = _gp_prepare(df)
    # Bridge looks for 'image' + 'image_right' — both must be populated.
    assert list(out["image"]) == ["L1", "L2"]
    assert list(out["image_right"]) == ["R1", "R2"]
    # Prompt carries the natural-language condition verbatim.
    assert "same color and brand" in out["prompt"].iloc[0]
    # System message advertises continuous scoring contract.
    sys_msg = out["system_message"].iloc[0]
    assert "float" in sys_msg.lower() and "0" in sys_msg and "1" in sys_msg


def test_gp_prepare_falls_back_when_condition_missing():
    df = pd.DataFrame({"left": ["L"], "right": ["R"]})
    out = _gp_prepare(df)
    assert "image" in out.columns and "image_right" in out.columns
    assert "prompt" in out.columns  # generic predicate fallback


def test_parse_score_handles_variants_and_clips_to_unit_interval():
    assert _parse_score("0.8") == 0.8
    assert _parse_score("0.95 (confident)") == 0.95
    assert _parse_score("1.0") == 1.0
    assert _parse_score("0") == 0.0
    # Clip out-of-range values
    assert _parse_score("2.5") == 1.0
    # Non-numeric → 0
    assert _parse_score("maybe") == 0.0
    assert _parse_score("") == 0.0


def test_gp_post_yields_continuous_score_and_match_from_cascade_t():
    raw = pd.DataFrame({
        "response": ["0.9", "0.1", "0.55", "not a number", "", "0.45"],
    })
    result = pd.DataFrame(index=range(6))
    result.attrs["_params"] = {"cascade_t0": 0.5}
    out = _gp_post(raw, result)
    assert list(out["score"]) == [0.9, 0.1, 0.55, 0.0, 0.0, 0.45]
    # match = score >= cascade_t0 (0.5)
    assert list(out["match"]) == [True, False, True, False, False, False]


# ── Catalog registration ─────────────────────────────────────────────────────


def test_logical_op_registered_with_correct_shape():
    from cadenza.catalog import CADENZA_CATALOG
    spec = CADENZA_CATALOG.logical_ops["OpImagePairMatch"]
    assert spec.op_type == "MAP"
    assert spec.modality == "image"
    assert spec.bindings == {"left": "image", "right": "image"}
    assert "condition" in spec.const_params
    out_names = {c.name for c in spec.outputs}
    assert out_names == {"match", "score"}


def test_physical_impl_registered():
    from cadenza.catalog import CADENZA_CATALOG
    assert "OpImagePairMatch" in CADENZA_CATALOG.physical_impls
