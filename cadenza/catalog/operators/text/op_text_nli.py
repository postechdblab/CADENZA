"""
OpTextNLI — Natural Language Inference operator.

Bindings:  {"left": "string", "right": "string"}
Outputs:   [label (ENTAILMENT|CONTRADICTION|NEUTRAL), score (float)]
op_type:   MAP

Stages:
  ScoreStage   (specialized)    : NliDeberta  premise/hypothesis → label + scores dict
  AlwaysStage  (general_purpose): TextGeneration  LLM JSON classification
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

# ── constants ─────────────────────────────────────────────────────────────────

_LABEL_MAP = {
    "entailment": "ENTAILMENT",
    "contradiction": "CONTRADICTION",
    "neutral": "NEUTRAL",
}
_VALID_LABELS = frozenset(_LABEL_MAP.values())


# ── specialized post-process ──────────────────────────────────────────────────

def _spec_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Map raw NLI labels to UPPER_CASE and extract per-label confidence score."""
    params = result.attrs.get("_params", {})
    result["label"] = (
        raw["label"]
        .map(_LABEL_MAP)
        .fillna(raw["label"].str.upper())
    )
    # scores col is a Dict[str, float]; key = original lowercase label
    scores = []
    for raw_label, scores_dict in zip(raw["label"], raw["scores"]):
        if isinstance(scores_dict, dict):
            scores.append(float(scores_dict.get(raw_label, 0.5)))
        else:
            scores.append(0.5)
    result["score"] = scores
    return result


# ── GP prepare / post-process ─────────────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Build LLM prompt for NLI classification."""
    params = df.attrs.get("_params", {})
    def _build(row):
        return (
            "Determine the logical relationship between the following two sentences.\n"
            f"Premise:    {row['left']}\n"
            f"Hypothesis: {row['right']}\n\n"
            'Respond ONLY with JSON: {"label": "<ENTAILMENT or CONTRADICTION or NEUTRAL>", '
            '"score": <0.0-1.0>}'
        )
    df = df.copy()
    df["prompt"] = df.apply(_build, axis=1)
    df["system_message"] = (
        "You are a precise NLI classifier. "
        "Return only valid JSON with label and score fields."
    )
    return df


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Parse LLM JSON response into label and score columns."""
    params = result.attrs.get("_params", {})
    labels, scores = [], []
    for resp in raw.get("response", pd.Series(dtype=str)).fillna(""):
        try:
            obj = parse_json_object(resp)
            lbl = str(obj.get("label", "NEUTRAL")).upper()
            if lbl not in _VALID_LABELS:
                lbl = "NEUTRAL"
            sc = float(obj.get("score", 0.5))
            sc = max(0.0, min(1.0, sc))
        except Exception:
            lbl, sc = "NEUTRAL", 0.5
        labels.append(lbl)
        scores.append(sc)
    result["label"] = labels
    result["score"] = scores
    return result


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_text_nli() -> PhysicalOperator:
    """Natural Language Inference: (left, right) → label + confidence score.

    ScoreStage quality: NLI confidence of the predicted label.
    Falls back to LLM classification when confidence is low.
    """
    return PhysicalOperator(
        stages=[
            ScoreStage(
                role="specialized",
                backend=ResourceBackend(spec=TextClassification.NLI.default),
                input_col_map={"left": "premise", "right": "hypothesis"},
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
