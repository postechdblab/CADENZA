"""
OpImagePairMatch — Pairwise image-pair match under a natural-language condition.

Bindings:  {"left": "image", "right": "image"}
Params:    condition (str) — pair predicate in natural language
Outputs:   [match (bool), score (float)]
op_type:   MAP

Stages:
  ScoreStage   (specialized)    : ImageSimilarity.clip — symmetric CLIP cosine
                                  sim between left and right. No LLM. Cascade
                                  on cascade_t0: high sim → accept as match
                                  (or reject low-sim pairs if predicate is
                                  "same X"); BO learns which side of the
                                  threshold "likely match" sits on per task.
  AlwaysStage  (general_purpose): VisionLanguage.default — multimodal LLM
                                  sees both images + the condition and
                                  returns a strict True/False judgment. Used
                                  as a cascade fallback ONLY for pairs the
                                  specialized stage did not resolve.

Designed so BO can minimise LLM calls: when CLIP sim is a reliable signal
for the condition (e.g. "same primary color"), BO tunes cascade_t0 to send
most rows to Stage 0 and only the borderline minority cascade to the LLM.
When the predicate is inherently harder for CLIP (e.g. "same brand"), BO
will set a threshold that routes more rows to the LLM — but that's a
tunable choice, not a hard-coded always-LLM policy.
"""
from __future__ import annotations

import pandas as pd

from cadenza.catalog.physical_operator import (
    AlwaysStage,
    PhysicalOperator,
    ResourceBackend,
    ScoreStage,
)
from cadenza.resource.tasks import ImageSimilarity, VisionLanguage


_SCORE_COL = "score"


# ── Stage 0 (specialized): CLIP image-image similarity ───────────────────────

def _spec_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Rename left/right into image1/image2 expected by the CLIP similarity
    resource. Same shape OpImageSim uses."""
    df = df.copy()
    df["image1"] = df["left"]
    df["image2"] = df["right"]
    return df


def _spec_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Lift the raw CLIP cosine similarity into our output contract.

    ``match`` is derived from the BO-tuned ``cascade_t0`` threshold —
    NOT a hard-coded 0.5 — so the ``match`` column stays consistent with
    the engine's cascade acceptance rule. Without this, BO could accept
    a Stage 0 row at cascade_t=0.3 while we stamped match=False because
    0.3 < 0.5, and a downstream FILTER on ``match`` would silently drop
    an accepted positive.

    The tune value is read from ``result.attrs["_params"]`` (stage
    runner copies the staged df into ``result`` before invoking
    post_process_fn, and ``df.attrs["_params"]`` carries the BO trial's
    actual cascade_t0) and falls back to the engine's own default (0.5)
    when the attr is missing — which keeps unit-test usage deterministic.
    """
    params = getattr(result, "attrs", {}).get("_params", {}) or {}
    try:
        cascade_t = float(params.get("cascade_t0", 0.5))
    except (TypeError, ValueError):
        cascade_t = 0.5

    scores = []
    for sc in raw.get("score", pd.Series(dtype=float)):
        try:
            scores.append(float(sc) if sc is not None else 0.0)
        except (TypeError, ValueError):
            scores.append(0.0)
    result[_SCORE_COL] = scores
    result["match"] = [s >= cascade_t for s in scores]
    return result


# ── Stage 1 (general_purpose): pairwise LLM judge ────────────────────────────

def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Build a continuous-confidence judge prompt for the LLM fallback.

    The bridge layer reads ``image`` + ``image_right`` and emits them with
    LEFT / RIGHT labels in a single multimodal message — same pairwise
    scaffold as the direct-exec _direct_join helper.

    The LLM returns a continuous ``[0, 1]`` confidence, not a binary
    True/False, so the downstream FILTER ``gt(score, t)`` threshold
    stays meaningful after cascade. (A binary 0/1 collapses the
    threshold space — every non-trivial cutoff gives identical filter
    behavior, defeating BO tuning.)
    """
    df = df.copy()
    # Populate LLM bridge's image slots. ``image`` is left, ``image_right``
    # is right — the LLMAdapterResource pulls both out of the dict-compatible
    # LLMResourceInput and lays them out as LEFT/RIGHT in the content list.
    df["image"] = df["left"]
    df["image_right"] = df["right"]

    cond = (
        df["condition"].iloc[0]
        if "condition" in df.columns
        else "the two images form a valid match"
    )
    cond_str = str(cond).strip()
    df["prompt"] = (
        f"CONDITION: {cond_str}\n\n"
        f"Rate how confident you are, on a scale from 0.0 (definitely "
        f"NOT a valid LEFT-RIGHT join under this condition) to 1.0 "
        f"(definitely a valid join), that the LEFT image pairs with "
        f"the RIGHT image under the condition above.\n\n"
        f"Respond with ONLY a single number between 0.0 and 1.0."
    )
    df["system_message"] = (
        "You are a calibrated pairwise image-pair matcher. You see LEFT "
        "and RIGHT images and a natural-language join condition, and "
        "return ONLY a float in [0, 1] — higher means the pair more "
        "clearly matches the condition."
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
    """Parse LLM numeric response; derive ``match`` from the same
    cascade threshold so the two columns stay consistent."""
    params = getattr(result, "attrs", {}).get("_params", {}) or {}
    try:
        cascade_t = float(params.get("cascade_t0", 0.5))
    except (TypeError, ValueError):
        cascade_t = 0.5

    scores = []
    for resp in raw.get("response", pd.Series(dtype=str)).fillna(""):
        scores.append(_parse_score(resp))
    result[_SCORE_COL] = scores
    result["match"] = [s >= cascade_t for s in scores]
    return result


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_image_pair_match() -> PhysicalOperator:
    """Pairwise image match: (left, right, condition) → (match bool, score).

    Stage 0 (specialized): CLIP image-image cosine sim (no LLM cost).
    Stage 1 (general_purpose, cascade fallback): multimodal LLM judge.
    """
    return PhysicalOperator(
        stages=[
            ScoreStage(
                role="specialized",
                backend=ResourceBackend(spec=ImageSimilarity.clip),
                input_col_map={"image1": "image1", "image2": "image2"},
                prepare_input_fn=_spec_prepare,
                post_process_fn=_spec_post,
                score_col=_SCORE_COL,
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
