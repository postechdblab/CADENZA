"""
OpTextSim — Semantic Text Similarity operator.

Bindings:  {"left": "string", "right": "string"}
Outputs:   [score (float)]
op_type:   MAP

Stages:
  ScoreStage   (specialized)    : TextRanking.STS.default — cross-encoder STS score [0, 1]
  AlwaysStage  (general_purpose): TextGeneration — LLM numeric similarity score
"""
from __future__ import annotations

import pandas as pd

from cadenza.catalog.operators._parse import parse_first_number, parse_json_object
from cadenza.catalog.physical_operator import (
    AlwaysStage,
    PhysicalOperator,
    ResourceBackend,
    ScoreStage,
)
from cadenza.resource.tasks import TextRanking, TextGeneration


# ── specialized post-process ──────────────────────────────────────────────────

def _spec_post(raw: pd.DataFrame, result: pd.DataFrame, params: dict) -> pd.DataFrame:
    result["score"] = pd.to_numeric(
        raw.get("similarity_score", pd.Series(dtype=float)), errors="coerce"
    ).fillna(0.5).clip(0.0, 1.0)
    return result


# ── GP prepare / post-process ─────────────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    def _build(row):
        return (
            "Rate the semantic similarity between the following two texts on a scale from 0.0 to 1.0. "
            "1.0 = identical meaning, 0.0 = completely unrelated.\n\n"
            f"Text A: {row['left']}\nText B: {row['right']}\n\n"
            'Respond ONLY with JSON: {"score": <0.0-1.0>}'
        )
    df = df.copy()
    df["prompt"] = df.apply(_build, axis=1)
    df["system_message"] = (
        "You are a semantic similarity scorer. Return only valid JSON with a score field."
    )
    return df


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame, params: dict) -> pd.DataFrame:
    scores = []
    for resp in raw.get("response", pd.Series(dtype=str)).fillna(""):
        try:
            obj = parse_json_object(resp)
            sc = float(obj.get("score", 0.5))
            scores.append(max(0.0, min(1.0, sc)))
        except Exception:
            sc = parse_first_number(resp)
            scores.append(max(0.0, min(1.0, sc)))
    result["score"] = scores
    return result


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_text_sim() -> PhysicalOperator:
    """Semantic Text Similarity: (left, right) → similarity score [0, 1].

    ScoreStage quality: cross-encoder STS score (high = confident match).
    Falls back to LLM numeric similarity estimation.
    """
    return PhysicalOperator(
        stages=[
            ScoreStage(
                role="specialized",
                backend=ResourceBackend(spec=TextRanking.STS.default),
                input_col_map={"left": "sentence1", "right": "sentence2"},
                post_process_fn=_spec_post,
                score_col="score",
            ),
            AlwaysStage(
                role="general_purpose",
                backend=ResourceBackend(spec=TextGeneration.default),
                prepare_input_fn=_gp_prepare,
                post_process_fn=_gp_post,
            ),
        ],
        op_type="MAP",
    )
