"""
OpImageTextSim — Image-Text cross-modal similarity operator.

Bindings:  {"image": "image", "query": "string"}
Outputs:   [score (float)]
op_type:   MAP

Stages:
  ScoreStage   (specialized)    : SigLIP image-text cosine similarity
  AlwaysStage  (general_purpose): VisionLanguage LLM numeric score

Direct image-text comparison without captioning intermediate step.
Essential for cross-modal sem_join (image × text description).
"""
from __future__ import annotations

import pandas as pd

from cadenza.catalog.physical_operator import (
    AlwaysStage,
    PhysicalOperator,
    ResourceBackend,
    ScoreStage,
)
from cadenza.resource.tasks import ImageTextSimilarity, VisionLanguage


# ── specialized post-process ──────────────────────────────────────────────────

def _spec_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Extract score from SigLIP output."""
    scores = []
    for sc in raw.get("score", pd.Series(dtype=float)):
        scores.append(float(sc) if sc is not None else 0.0)
    result["score"] = scores
    return result


# ── GP prepare / post-process ─────────────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Build VisionLanguage prompt for image-text similarity scoring."""
    df = df.copy()
    df["prompt"] = df["query"].apply(
        lambda q: (
            f"Rate how well this image matches the following description on a scale of 0.0 to 1.0. "
            f'Description: "{q}"\n\n'
            f"Respond with ONLY a single number between 0.0 and 1.0."
        )
    )
    df["system_message"] = (
        "You are an image-text relevance scorer. "
        "Return only a single float between 0.0 and 1.0."
    )
    return df


def _parse_score(text: str) -> float:
    """Extract a float from LLM response."""
    import re
    m = re.search(r"(\d+\.?\d*)", str(text))
    if m:
        val = float(m.group(1))
        return min(max(val, 0.0), 1.0)
    return 0.0


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Parse LLM numeric response."""
    scores = []
    for resp in raw.get("response", pd.Series(dtype=str)).fillna(""):
        scores.append(_parse_score(resp))
    result["score"] = scores
    return result


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_image_text_sim() -> PhysicalOperator:
    """Image-Text Similarity: image + query text → score.

    Direct cross-modal comparison using SigLIP (no captioning step).
    ScoreStage quality: SigLIP sigmoid score.
    Falls back to VisionLanguage LLM when SigLIP confidence is low.
    """
    return PhysicalOperator(
        stages=[
            ScoreStage(
                role="specialized",
                backend=ResourceBackend(spec=ImageTextSimilarity.default),
                input_col_map={"image": "image", "query": "query"},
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
