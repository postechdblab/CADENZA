"""
OpTextSenti — Sentiment Analysis operator.

Bindings:  {"input": "string"}
Const params: granularity ("binary"|"trinary"|"stars5", default "trinary")
Outputs:   [polarity (string), score (float)]
op_type:   MAP

Stages:
  ScoreStage   (specialized)    : Sentiment.multilingual  — text → 5-class label + score
  AlwaysStage  (general_purpose): TextGeneration          — LLM JSON classification
"""
from __future__ import annotations

import pandas as pd

from cadenza.catalog.operators._parse import parse_json_object
from cadenza.catalog.physical_operator import (
    AlwaysStage,
    ScoreStage,
    PhysicalOperator,
    ResourceBackend,
)
from cadenza.resource.tasks import TextClassification, TextGeneration


# ── label mapping tables ──────────────────────────────────────────────────────

_BINARY = {
    "Very Negative": "NEGATIVE",
    "Negative": "NEGATIVE",
    "Neutral": "POSITIVE",
    "Positive": "POSITIVE",
    "Very Positive": "POSITIVE",
}
_TRINARY = {
    "Very Negative": "NEGATIVE",
    "Negative": "NEGATIVE",
    "Neutral": "NEUTRAL",
    "Positive": "POSITIVE",
    "Very Positive": "POSITIVE",
}
_STARS5 = {
    "Very Negative": "1",
    "Negative": "2",
    "Neutral": "3",
    "Positive": "4",
    "Very Positive": "5",
}

_LABEL_MAPS = {
    "binary": _BINARY,
    "trinary": _TRINARY,
    "stars5": _STARS5,
}

_VALID_POLARITY = {
    "binary": frozenset(_BINARY.values()),
    "trinary": frozenset(_TRINARY.values()),
    "stars5": frozenset(_STARS5.values()),
}


# ── specialized post-process ──────────────────────────────────────────────────

def _spec_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Map 5-class sentiment label to granularity-specific polarity string."""
    params = result.attrs.get("_params", {})
    granularity = str(params.get("granularity", "trinary")).lower()
    label_map = _LABEL_MAPS.get(granularity, _TRINARY)

    result["polarity"] = (
        raw["label"]
        .map(label_map)
        .fillna("NEUTRAL")
    )
    result["score"] = pd.to_numeric(raw.get("score", pd.Series(dtype=float)), errors="coerce").fillna(0.5)
    return result


# ── GP prepare / post-process ─────────────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Build LLM prompt for sentiment classification."""
    params = df.attrs.get("_params", {})
    granularity = str(params.get("granularity", "trinary")).lower()
    valid = sorted(_VALID_POLARITY.get(granularity, _VALID_POLARITY["trinary"]))
    labels_str = ", ".join(f'"{lbl}"' for lbl in valid)

    def _build(row):
        return (
            f"Classify the sentiment of the following text into exactly one of: [{labels_str}].\n"
            f"Text: {row['input']}\n\n"
            f'Respond ONLY with JSON: {{"polarity": "<one of the labels>", "score": <0.0-1.0>}}'
        )

    df = df.copy()
    df["prompt"] = df.apply(_build, axis=1)
    df["system_message"] = (
        "You are a precise sentiment classifier. "
        "Return only valid JSON with polarity and score fields."
    )
    return df


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Parse LLM JSON response into polarity and score."""
    params = result.attrs.get("_params", {})
    granularity = str(params.get("granularity", "trinary")).lower()
    valid = _VALID_POLARITY.get(granularity, _VALID_POLARITY["trinary"])
    default_polarity = "NEUTRAL" if "NEUTRAL" in valid else next(iter(sorted(valid)))

    polarities, scores = [], []
    for resp in raw.get("response", pd.Series(dtype=str)).fillna(""):
        try:
            obj = parse_json_object(resp)
            pol = str(obj.get("polarity", "")).upper()
            if pol not in valid:
                pol = default_polarity
            sc = float(obj.get("score", 0.5))
            sc = max(0.0, min(1.0, sc))
        except Exception:
            pol, sc = default_polarity, 0.5
        polarities.append(pol)
        scores.append(sc)
    result["polarity"] = polarities
    result["score"] = scores
    return result


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_text_senti() -> PhysicalOperator:
    """Sentiment Analysis: input text → polarity label + confidence score.

    ScoreStage quality: multilingual sentiment model's confidence score.
    Falls back to LLM classification when confidence is low.
    """
    return PhysicalOperator(
        stages=[
            ScoreStage(
                role="specialized",
                backend=ResourceBackend(spec=TextClassification.Sentiment.multilingual),
                input_col_map={"input": "text"},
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
