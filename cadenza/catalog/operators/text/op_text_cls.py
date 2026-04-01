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

import pandas as pd

from cadenza.catalog.operators._parse import parse_json_object
from cadenza.catalog.physical_operator import (
    AlwaysStage,
    ScoreStage,
    PhysicalOperator,
    ResourceBackend,
)
from cadenza.resource.tasks import TextClassification, TextGeneration


# ── specialized prepare ───────────────────────────────────────────────────────

def _spec_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Inject labels from params as columns required by BartZeroShot resource."""
    params = df.attrs.get("_params", {})
    labels = list(params.get("labels", []))
    df = df.copy()
    df["candidate_labels"] = [labels] * len(df)
    df["multi_label"] = False
    return df


# ── GP prepare / post-process ─────────────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Build LLM prompt for zero-shot classification."""
    params = df.attrs.get("_params", {})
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


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Parse LLM JSON response into label and score."""
    params = result.attrs.get("_params", {})
    valid_labels = sorted(params.get("labels", []))  # sorted for determinism
    valid_set = set(valid_labels)
    default_label = valid_labels[0] if valid_labels else ""
    labels, scores = [], []
    for resp in raw.get("response", pd.Series(dtype=str)).fillna(""):
        try:
            obj = parse_json_object(resp)
            lbl = str(obj.get("label", ""))
            sc = float(obj.get("score", 0.5))
            sc = max(0.0, min(1.0, sc))
            if valid_set and lbl not in valid_set:
                lbl = default_label
        except Exception:
            lbl = default_label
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
