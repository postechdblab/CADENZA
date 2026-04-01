"""
OpImagePairScore — Image–Query Relevance Scoring operator.

Bindings:  {"left": "image (URL, path, or PIL Image)", "right": "text query (string)"}
Outputs:   [score (float)]
op_type:   MAP

Computes a relevance / similarity score between an image and a text description
using CLIP zero-shot image–text matching (cosine similarity in embedding space).

Stages:
  ScoreStage   (specialized)    : ZeroShotImageClassification.default — CLIP image-text score
  AlwaysStage  (general_purpose): VisionLanguage.default — multimodal LLM numeric score
"""
from __future__ import annotations

import pandas as pd

from cadenza.catalog.physical_operator import (
    AlwaysStage,
    PhysicalOperator,
    ResourceBackend,
    ScoreStage,
)
from cadenza.catalog.operators._parse import parse_first_number, parse_json_object
from cadenza.resource.tasks import VisionLanguage, ZeroShotImageClassification


# ── specialized prepare / post-process ───────────────────────────────────────

def _spec_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Wrap the 'right' text query as a single-element candidate_labels list for CLIP."""
    params = df.attrs.get("_params", {})
    df = df.copy()
    df["candidate_labels"] = [[str(r)] for r in df["right"]]
    return df


def _spec_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Extract the top (and only) prediction score from CLIP predictions."""
    params = result.attrs.get("_params", {})
    scores = []
    for preds in raw.get("predictions", pd.Series(dtype=object)):
        if isinstance(preds, list) and preds:
            top = preds[0]
            if hasattr(top, "score"):
                scores.append(max(0.0, min(1.0, float(top.score))))
            elif isinstance(top, dict):
                scores.append(max(0.0, min(1.0, float(top.get("score", 0.5)))))
            else:
                scores.append(0.5)
        else:
            scores.append(0.0)
    result["score"] = scores
    return result


# ── GP prepare / post-process ─────────────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Build VisionLanguage prompt for image–query relevance scoring."""
    params = df.attrs.get("_params", {})
    df = df.copy()

    def _build(row):
        query = str(row.get("right", ""))
        return (
            f'On a scale from 0.0 to 1.0, how relevant is this image to the query: "{query}"? '
            "1.0 = perfectly relevant, 0.0 = completely irrelevant. "
            'Respond ONLY with JSON: {"score": <0.0-1.0>}'
        )

    df["prompt"] = df.apply(_build, axis=1)
    df["system_message"] = (
        "You are a precise image relevance scorer. Return only valid JSON with a score field."
    )
    return df


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Parse VisionLanguage JSON response into a relevance score."""
    params = result.attrs.get("_params", {})
    scores = []
    for resp in raw.get("response", pd.Series(dtype=str)).fillna(""):
        try:
            obj = parse_json_object(resp)
            sc = float(obj.get("score", 0.5))
            scores.append(max(0.0, min(1.0, sc)))
        except Exception:
            # Last-resort: try to parse a bare float from the response
            sc = parse_first_number(resp)
            scores.append(max(0.0, min(1.0, sc)))
    result["score"] = scores
    return result


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_image_pair_score() -> PhysicalOperator:
    """Image–Query Pair Score: (left: image, right: text) → relevance score [0, 1].

    ScoreStage quality: CLIP cosine similarity score between image and text.
    Falls back to VisionLanguage LLM for numeric relevance estimation.
    """
    return PhysicalOperator(
        stages=[
            ScoreStage(
                role="specialized",
                backend=ResourceBackend(spec=ZeroShotImageClassification.default),
                input_col_map={"left": "image"},
                prepare_input_fn=_spec_prepare,
                post_process_fn=_spec_post,
                score_col="score",
            ),
            AlwaysStage(
                role="general_purpose",
                backend=ResourceBackend(spec=VisionLanguage.default),
                input_col_map={"left": "image"},
                prepare_input_fn=_gp_prepare,
                post_process_fn=_gp_post,
            ),
        ],
        op_type="MAP",
    )
