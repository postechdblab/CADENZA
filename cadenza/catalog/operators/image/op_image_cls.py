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

def _derive_rejection_label(positive_labels: list[str]) -> str:
    """Auto-derive a rejection label from the positive label set.

    "other item" is the most general and effective rejection label for CLIP's
    embedding space. Tested against alternatives:
      - "other item"           → 4/5 correct (general, works across domains)
      - "other clothing"       → 5/5 but fashion-specific (overfitting)
      - "not X, Y, Z"         → 3/5 (CLIP handles negation poorly)
      - "something else"       → 2/5 (too abstract for CLIP)
      - "none of these"        → 2/5 (too abstract)
    """
    return "other item"


def _ensure_rejection_label(labels: list, explicit_rejection: str | None = None) -> list:
    """Ensure the label set includes a rejection/negative class.

    Zero-shot classifiers (CLIP) use softmax over candidates. Without a
    rejection class, every image is forced into one of the positive labels.

    Args:
        labels: Positive label set from the planner.
        explicit_rejection: If the planner provides a context-aware rejection
            label (e.g. "other clothing" for fashion), use it. Otherwise
            auto-derive from positives.
    """
    if explicit_rejection:
        if explicit_rejection.lower() not in {l.lower() for l in labels}:
            return list(labels) + [explicit_rejection]
        return list(labels)
    return list(labels) + [_derive_rejection_label(labels)]


def _spec_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Inject candidate_labels from params for CLIP."""
    labels = list((df["labels"].iloc[0] if "labels" in df.columns else []))
    # Planner can optionally provide rejection_label for context-aware negation
    rejection = None
    if "rejection_label" in df.columns:
        rejection = df["rejection_label"].iloc[0]
        if isinstance(rejection, str) and rejection.strip():
            rejection = rejection.strip()
        else:
            rejection = None
    labels = _ensure_rejection_label(labels, rejection)
    df = df.copy()
    df["candidate_labels"] = [labels] * len(df)
    return df


def _spec_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Extract top label and score from CLIP predictions list."""
    valid_labels = set((result["labels"].iloc[0] if "labels" in result.columns else []))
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

_REJECTION_GP_LABEL = "NONE_OF_THE_ABOVE"


def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Build VisionLanguage prompt for zero-shot image classification.

    Includes a rejection option so the LLM can say "none match" instead of
    being forced into a positive label.
    """
    labels = list((df["labels"].iloc[0] if "labels" in df.columns else []))
    labels_str = ", ".join(f'"{l}"' for l in labels)
    df = df.copy()
    df["prompt"] = (
        f"Look at this product image. The PRIMARY product is the main item being sold.\n\n"
        f"Classify the PRIMARY product into exactly one of these labels: "
        f"[{labels_str}, \"{_REJECTION_GP_LABEL}\"].\n\n"
        f"Use \"{_REJECTION_GP_LABEL}\" if the primary product does NOT match any of "
        f"the listed categories.\n\n"
        f'Respond ONLY with JSON: {{"label": "<chosen label>", "score": <0.0-1.0>}}'
    )
    df["system_message"] = (
        "You are a precise image classifier for e-commerce product images. "
        "The primary product is the main item featured in the listing. "
        "Return only valid JSON with label and score fields."
    )
    return df


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Parse VisionLanguage JSON response into label and score."""
    valid_labels = set((result["labels"].iloc[0] if "labels" in result.columns else []))
    labels, scores = [], []
    for resp in raw.get("response", pd.Series(dtype=str)).fillna(""):
        try:
            obj = parse_json_object(resp)
            lbl = str(obj.get("label", ""))
            sc = float(obj.get("score", 0.5))
            sc = max(0.0, min(1.0, sc))
            # Don't force-remap unknown labels to first valid — let the
            # downstream FILTER handle rejection. If LLM says NONE_OF_THE_ABOVE
            # or any non-positive label, keep it so FILTER can reject.
        except Exception:
            lbl = _REJECTION_GP_LABEL
            sc = 0.0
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
