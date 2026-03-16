"""
OpTextCls — Zero-Shot Text Classification operator.

Bindings:   {"input": "string"}
Const params: labels (list[str], up to 8)
Outputs:    [label (string), score (float)]
op_type:    MAP

Stages:
  ScoreStage   (specialized)    : BartZeroShot  — text + candidate_labels + multi_label
  AlwaysStage  (general_purpose): TextGeneration — LLM JSON classification
"""
from __future__ import annotations

import json
import re

import pandas as pd

from cadenza.catalog.physical_operator import (
    AlwaysStage,
    ScoreStage,
    PhysicalOperator,
    ResourceBackend,
)
from cadenza.resource.tasks import TextClassification, TextGeneration


# ── specialized prepare ───────────────────────────────────────────────────────

def _spec_prepare(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Inject labels from params as columns required by BartZeroShot resource."""
    labels = list(params.get("labels", []))
    df = df.copy()
    df["candidate_labels"] = [labels] * len(df)
    df["multi_label"] = False
    return df


# ── GP prepare / post-process ─────────────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Build LLM prompt for zero-shot classification."""
    labels = list(params.get("labels", []))
    labels_str = ", ".join(f'"{l}"' for l in labels)

    def _build(row):
        return (
            f"Classify the following text into exactly one of these labels: [{labels_str}].\n"
            f"Text: {row['input']}\n\n"
            f'Respond ONLY with JSON: {{"label": "<one of the labels>", "score": <0.0-1.0>}}'
        )

    df = df.copy()
    df["prompt"] = df.apply(_build, axis=1)
    df["system_message"] = (
        "You are a precise text classifier. "
        "Return only valid JSON with label and score fields."
    )
    return df


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Parse LLM JSON response into label and score."""
    valid_labels = set(params.get("labels", []))
    labels, scores = [], []
    for resp in raw.get("response", pd.Series(dtype=str)).fillna(""):
        try:
            m = re.search(r"\{.*\}", str(resp), re.DOTALL)
            obj = json.loads(m.group(0)) if m else {}
            lbl = str(obj.get("label", ""))
            sc = float(obj.get("score", 0.5))
            sc = max(0.0, min(1.0, sc))
            if valid_labels and lbl not in valid_labels:
                lbl = next(iter(valid_labels), lbl)
        except Exception:
            lbl = next(iter(valid_labels), "")
            sc = 0.5
        labels.append(lbl)
        scores.append(sc)
    result["label"] = labels
    result["score"] = scores
    return result


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_text_cls() -> PhysicalOperator:
    """Zero-Shot Text Classification: input text → label + confidence score.

    ScoreStage quality: BART zero-shot top_score (the winning label's confidence).
    Falls back to LLM classification when confidence is low.
    """
    return PhysicalOperator(
        stages=[
            ScoreStage(
                role="specialized",
                backend=ResourceBackend(spec=TextClassification.ZeroShot.default),
                input_col_map={"input": "text"},
                prepare_input_fn=_spec_prepare,
                output_col_map={"top_label": "label", "top_score": "score"},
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
