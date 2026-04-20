"""
OpImageBoolPredicate — Zero-shot visual boolean predicate.

Bindings: {"image": "image", "predicate": "string"}
Outputs:  [score (float ∈ [0, 1]) representing P(predicate holds | image)]
op_type:  MAP

Stages:
  ScoreStage (specialized): SigLIP zero-shot classification over a
      POS vs NEG template pair (softmax). P(pos) is the returned score.
      BO-tunable: a FILTER downstream uses `gt(score, t)` where ``t`` is
      a BO-learned threshold.

Purpose:
  The primitive for conjunctive boolean visual filters — each atomic
  conjunct in an intent like "sports shoe AND yellow AND silver" maps
  to ONE OpImageBoolPredicate node asking about a single visible
  attribute. SigLIP pos/neg softmax produces well-separated scores
  (gold vs non-gold clusters) unlike the generic image-text sigmoid in
  OpImageTextSim, which flattens to ~0 for arbitrary templates and
  collapses recall.

Scope:
  Visually grounded predicates only — object category, color,
  material, visible attribute, simple action/state. Not intended for
  abstract or non-visual claims ("expensive item", "rare breed", "formal
  outfit"). Route those to OpImageVQA (LLM-backed) instead.

No AlwaysStage LLM fallback yet — empirically F1=1.0 on our motivating
Q2 ecomm benchmark without any LLM call. Adding fallback later is
opt-in if we find a long tail of ambiguous low-confidence rows.
"""
from __future__ import annotations

import pandas as pd

from cadenza.catalog.physical_operator import (
    AlwaysStage,
    PhysicalOperator,
    ResourceBackend,
    ScoreStage,
)
from cadenza.resource.tasks import ImageBoolPredicate, VisionLanguage


def _spec_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Lift SigLIP pos/neg softmax P(pos) into the operator output."""
    scores = []
    for sc in raw.get("score", pd.Series(dtype=float)):
        try:
            scores.append(float(sc) if sc is not None else 0.0)
        except (TypeError, ValueError):
            scores.append(0.0)
    result["score"] = scores
    return result


# ── GP prepare / post-process (fallback for low-confidence SigLIP rows) ──────

def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Ask the multimodal LLM for a CONTINUOUS confidence score.

    This is the cascade FALLBACK — only runs for rows whose SigLIP
    Stage-0 score lands in the BO-tuned uncertainty band. A continuous
    confidence (not Yes/No) keeps the downstream FILTER ``gt(score, t)``
    meaningful even for cascaded rows: a single binary 0/1 collapses the
    threshold space, because any ``0 < t < 1`` gives identical filter
    behavior on binary answers. The continuous scale lets BO interpolate
    a real cutoff per attribute on a mix of SigLIP scores and LLM scores.
    """
    df = df.copy()
    df["prompt"] = df["predicate"].apply(
        lambda p: (
            f"Rate how confident you are that the image satisfies the "
            f"following predicate on a scale from 0.0 (definitely does "
            f"NOT hold) to 1.0 (definitely holds).\n\n"
            f"Predicate: {p}\n\n"
            f"Respond with ONLY a single number between 0.0 and 1.0."
        )
    )
    df["system_message"] = (
        "You are a calibrated visual predicate scorer. Return only a "
        "single float between 0.0 and 1.0 — higher means the predicate "
        "more clearly holds for the image."
    )
    return df


def _parse_score(text: str) -> float:
    """Extract the first float from an LLM response; clip to [0, 1]."""
    import re
    m = re.search(r"(\d+\.?\d*)", str(text))
    if m:
        try:
            val = float(m.group(1))
            return min(max(val, 0.0), 1.0)
        except ValueError:
            pass
    return 0.0


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Parse LLM numeric response into a [0, 1] confidence."""
    scores = []
    for resp in raw.get("response", pd.Series(dtype=str)).fillna(""):
        scores.append(_parse_score(resp))
    result["score"] = scores
    return result


def make_op_image_bool_predicate() -> PhysicalOperator:
    """Image + predicate (text) → P(predicate holds | image) ∈ [0, 1].

    Stage 0 specialized: SigLIP zero-shot with POS vs NEG template pair,
    softmax over logits_per_image.
    Stage 1 general-purpose: multimodal LLM Yes/No judgement, only
    invoked for rows the BO cascade threshold leaves unresolved (the
    engine requires an AlwaysStage at the end of every PhysicalOperator;
    BO learns a cascade_t0 that routes nearly every row to SigLIP in
    practice, so LLM cost stays negligible).
    """
    return PhysicalOperator(
        stages=[
            ScoreStage(
                role="specialized",
                backend=ResourceBackend(spec=ImageBoolPredicate.default),
                input_col_map={"image": "image", "predicate": "predicate"},
                post_process_fn=_spec_post,
                score_col="score",
            ),
            AlwaysStage(
                role="general_purpose",
                backend=ResourceBackend(spec=VisionLanguage.default),
                input_col_map={"image": "image"},
                prepare_input_fn=_gp_prepare,
                post_process_fn=_gp_post,
            ),
        ],
        op_type="MAP",
    )
