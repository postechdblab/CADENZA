"""
OpImageCls — Zero-Shot Image Classification operator.

Bindings:  {"input": "image (URL, path, or PIL Image)"}
Params:    labels (list[str], up to 8) — candidate labels to classify against
Outputs:   [label (string), score (float)]
op_type:   MAP

Stages:
  ScoreStage   (specialized)    : ZeroShotImageClassification.default — CLIP
  AlwaysStage  (general_purpose): VisionLanguage.default — multimodal LLM JSON
"""
from __future__ import annotations

import pandas as pd

from cadenza.catalog.physical_operator import (
    AlwaysStage,
    PhysicalOperator,
    ResourceBackend,
    ScoreStage,
)
from cadenza.catalog.operators._parse import parse_json_object
from cadenza.resource.tasks import VisionLanguage, ZeroShotImageClassification


# ── specialized prepare / post-process ───────────────────────────────────────

def _spec_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Inject candidate_labels from params for CLIP."""
    params = df.attrs.get("_params", {})
    labels = list(params.get("labels", []))
    df = df.copy()
    df["candidate_labels"] = [labels] * len(df)
    return df


def _spec_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Extract top label and score from CLIP predictions list."""
    params = result.attrs.get("_params", {})
    valid_labels = set(params.get("labels", []))
    labels, scores = [], []
    for preds in raw.get("predictions", pd.Series(dtype=object)):
        if isinstance(preds, list) and preds:
            top = preds[0]
            if hasattr(top, "label"):
                lbl, sc = top.label, float(top.score)
            elif isinstance(top, dict):
                lbl, sc = str(top.get("label", "")), float(top.get("score", 0.0))
            else:
                lbl, sc = "", 0.0
        else:
            lbl, sc = next(iter(valid_labels), ""), 0.0
        labels.append(lbl.upper().replace(" ", "_"))
        scores.append(max(0.0, min(1.0, sc)))
    result["label"] = labels
    result["score"] = scores
    return result


# ── GP prepare / post-process ─────────────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Build VisionLanguage prompt for zero-shot image classification."""
    params = df.attrs.get("_params", {})
    labels = list(params.get("labels", []))
    labels_str = ", ".join(f'"{l}"' for l in labels)
    df = df.copy()
    df["prompt"] = (
        f"Classify the image into exactly one of these labels: [{labels_str}]. "
        f'Respond ONLY with JSON: {{"label": "<chosen label>", "score": <0.0-1.0>}}'
    )
    df["system_message"] = (
        "You are a precise image classifier. Return only valid JSON with label and score fields."
    )
    return df


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Parse VisionLanguage JSON response into label and score."""
    params = result.attrs.get("_params", {})
    valid_labels = set(params.get("labels", []))
    labels, scores = [], []
    for resp in raw.get("response", pd.Series(dtype=str)).fillna(""):
        try:
            obj = parse_json_object(resp)
            lbl = str(obj.get("label", ""))
            sc = float(obj.get("score", 0.5))
            sc = max(0.0, min(1.0, sc))
            if valid_labels and lbl not in valid_labels:
                lbl = next(iter(valid_labels), lbl)
        except Exception:
            lbl = next(iter(valid_labels), "")
            sc = 0.5
        labels.append(lbl.upper().replace(" ", "_"))
        scores.append(sc)
    result["label"] = labels
    result["score"] = scores
    return result


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_image_cls() -> PhysicalOperator:
    """Zero-Shot Image Classification: input image + labels (param) → label + score.

    ScoreStage quality: CLIP top-label confidence score.
    Falls back to VisionLanguage LLM when CLIP confidence is low.
    """
    return PhysicalOperator(
        stages=[
            ScoreStage(
                role="specialized",
                backend=ResourceBackend(spec=ZeroShotImageClassification.default),
                input_col_map={"input": "image"},
                prepare_input_fn=_spec_prepare,
                post_process_fn=_spec_post,
                score_col="score",
            ),
            AlwaysStage(
                role="general_purpose",
                backend=ResourceBackend(spec=VisionLanguage.default),
                input_col_map={"input": "image"},
                prepare_input_fn=_gp_prepare,
                post_process_fn=_gp_post,
            ),
        ],
        op_type="MAP",
    )
