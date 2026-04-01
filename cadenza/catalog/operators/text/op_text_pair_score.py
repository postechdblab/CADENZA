"""
OpTextPairScore — Text Pair Scoring (semantic similarity / relevance) operator.

Bindings:  {"left": "string", "right": "string"}
Outputs:   [score (float, 0-1)]
op_type:   MAP

Stages:
  ScoreStage   (specialized)    : TextRanking.Reranking.default  left→query, right→document
  AlwaysStage  (general_purpose): TextGeneration  LLM scoring + Jaccard fallback
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from cadenza.catalog.operators._parse import parse_json_object
from cadenza.catalog.physical_operator import (
    AlwaysStage,
    ScoreStage,
    PhysicalOperator,
    ResourceBackend,
)
from cadenza.resource.tasks import TextGeneration, TextRanking


# ── specialized post-process ──────────────────────────────────────────────────

def _spec_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Sigmoid-normalize raw reranker scores to [0, 1].

    The MsMarco reranker returns unbounded log-odds scores; sigmoid maps them
    to probabilities.  temperature (default 1.0) controls sharpness.
    """
    params = result.attrs.get("_params", {})
    temperature = max(float(params.get("temperature", 1.0)), 1e-6)
    raw_scores = pd.to_numeric(raw["score"], errors="coerce").fillna(0.0)
    result["score"] = (
        (1.0 / (1.0 + np.exp(-raw_scores / temperature)))
        .clip(0.0, 1.0)
        .values
    )
    return result


# ── GP prepare / post-process ─────────────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Build LLM prompt for semantic similarity scoring."""
    params = df.attrs.get("_params", {})
    def _build(row):
        return (
            "Rate the semantic similarity between the following two texts "
            "on a scale from 0.0 (completely unrelated) to 1.0 (identical meaning).\n"
            f"Text A: {row['left']}\n"
            f"Text B: {row['right']}\n\n"
            'Respond ONLY with JSON: {"score": <0.0-1.0>}'
        )
    df = df.copy()
    df["prompt"] = df.apply(_build, axis=1)
    df["system_message"] = (
        "You are a semantic similarity evaluator. Return only valid JSON."
    )
    return df


def _jaccard(a: str, b: str) -> float:
    """Token-level Jaccard similarity used as last-resort fallback."""
    ta = set(str(a).lower().split())
    tb = set(str(b).lower().split())
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Parse LLM score; fall back to Jaccard similarity on parse failure."""
    params = result.attrs.get("_params", {})
    scores = []
    left_col = result["left"] if "left" in result.columns else pd.Series([""] * len(result))
    right_col = result["right"] if "right" in result.columns else pd.Series([""] * len(result))

    for i, resp in enumerate(raw.get("response", pd.Series(dtype=str)).fillna("")):
        try:
            obj = parse_json_object(resp)
            sc = float(obj.get("score", -1))
            if 0.0 <= sc <= 1.0:
                scores.append(sc)
                continue
        except Exception:
            pass
        # Fallback: Jaccard similarity
        scores.append(_jaccard(str(left_col.iloc[i]), str(right_col.iloc[i])))

    result["score"] = scores
    return result


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_text_pair_score() -> PhysicalOperator:
    """Text Pair Scoring: (left, right) → relevance/similarity score in [0, 1].

    ScoreStage quality: sigmoid-normalized reranker score.
    Falls back to LLM scoring (with Jaccard fallback) when quality is low.
    """
    return PhysicalOperator(
        stages=[
            ScoreStage(
                role="specialized",
                backend=ResourceBackend(spec=TextRanking.Reranking.default),
                input_col_map={"left": "query", "right": "document"},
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
