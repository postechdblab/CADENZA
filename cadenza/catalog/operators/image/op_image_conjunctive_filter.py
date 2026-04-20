"""
OpImageConjunctiveFilter — compound conjunction of visual boolean predicates.

Bindings:     {"image": "image"}
Const params: {"predicates": List[str]}
Outputs:      [score (float ∈ [0, 1]) — min-confidence across all predicates]
op_type:      MAP

Structure:
  Stage 0 (specialized): SigLIP pos/neg softmax PER predicate, score = MIN
      across per-predicate P(holds). One SigLIP batch handles all N
      predicates for a row in a single call to
      ``SigLIPImageConjunctivePredicatesResource``.
  Stage 1 (general_purpose, cascade fallback): ONE LLM call per row
      that rates the joint conjunction on a continuous 0.0–1.0 scale.
      This is the critical fix for the "N-way fallback blow-up" that
      OpImageBoolPredicate × N produces when the LLM has to run N times
      per row. One compound call also lets the LLM cross-check attributes
      against each other.

Usage pattern (planner):
  Instead of emitting N OpImageBoolPredicate nodes + FILTER with
  and(gt(pred_0_score, t0), ..., gt(pred_{N-1}_score, t_{N-1})), emit
  ONE OpImageConjunctiveFilter(predicates=[...]) node + FILTER with
  gt(score, {tune: t}). BO tunes a single threshold against a single
  continuous score, which works cleanly on mixed SigLIP / LLM outputs.

Scope: visually grounded conjunctions only (object + color + material
+ visible feature). Abstract claims route through OpImageVQA instead.
"""
from __future__ import annotations

import pandas as pd

from cadenza.catalog.physical_operator import (
    AlwaysStage,
    PhysicalOperator,
    ResourceBackend,
    ScoreStage,
)
from cadenza.resource.tasks import ImageConjunctivePredicates, VisionLanguage


# ── specialized post-process ──────────────────────────────────────────────────

def _spec_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    scores = []
    for sc in raw.get("score", pd.Series(dtype=float)):
        try:
            scores.append(float(sc) if sc is not None else 0.0)
        except (TypeError, ValueError):
            scores.append(0.0)
    result["score"] = scores
    return result


# ── GP prepare / post-process ─────────────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Build one compound prompt per row evaluating ALL predicates jointly.

    ``df['predicates']`` is a list-of-strings column (same value across
    rows of a single BO trial — it's a const_param). The LLM is asked to
    rate a CONTINUOUS confidence that ALL listed predicates hold for the
    image. Using one compound call instead of N separate cascades cuts
    LLM cost ~N× and lets the model cross-check attributes against each
    other (e.g. "yellow" accents only count if they appear on the claimed
    object).
    """
    df = df.copy()

    def _fmt(predicates: object) -> str:
        items: list
        if isinstance(predicates, (list, tuple)):
            items = [str(p) for p in predicates]
        elif isinstance(predicates, str):
            items = [predicates]
        else:
            items = [str(predicates)]
        bullets = "\n".join(f"  {i+1}. {p}" for i, p in enumerate(items))
        return (
            "Rate how confident you are, on a scale from 0.0 (the image "
            "clearly does NOT satisfy the full conjunction) to 1.0 (the "
            "image clearly DOES satisfy every condition), that ALL of the "
            "following predicates hold simultaneously for the image:\n\n"
            f"{bullets}\n\n"
            "Respond with ONLY a single number between 0.0 and 1.0."
        )

    df["prompt"] = df["predicates"].apply(_fmt)
    df["system_message"] = (
        "You are a calibrated visual conjunction scorer. Return ONLY a "
        "single float in [0, 1] — higher means all listed predicates more "
        "clearly hold for the image."
    )
    return df


def _parse_score(text: str) -> float:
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
    scores = []
    for resp in raw.get("response", pd.Series(dtype=str)).fillna(""):
        scores.append(_parse_score(resp))
    result["score"] = scores
    return result


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_image_conjunctive_filter() -> PhysicalOperator:
    return PhysicalOperator(
        stages=[
            ScoreStage(
                role="specialized",
                backend=ResourceBackend(spec=ImageConjunctivePredicates.default),
                input_col_map={"image": "image", "predicates": "predicates"},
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
