"""
OpImageFace — Facial Expression Recognition operator.

Bindings:  {"input": "image (URL, path, or PIL Image)"}
Outputs:   [emotion (string), score (float)]
op_type:   MAP

Stages:
  BinaryStage  (specialized)    : FaceEmotion.default — ViT face expression classifier (7 classes)
  AlwaysStage  (general_purpose): VisionLanguage.default — multimodal LLM emotion assessment
"""
from __future__ import annotations

import json
import re

import pandas as pd

from cadenza.catalog.physical_operator import (
    AlwaysStage,
    BinaryStage,
    PhysicalOperator,
    ResourceBackend,
)
from cadenza.resource.tasks import FaceEmotion, VisionLanguage

_VALID_EMOTIONS = frozenset(
    ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
)


# ── specialized post-process ──────────────────────────────────────────────────

def _spec_post(raw: pd.DataFrame, result: pd.DataFrame, params: dict) -> pd.DataFrame:
    result["emotion"] = (
        raw.get("emotion", pd.Series(dtype=str))
        .fillna("neutral")
        .str.lower()
    )
    result["score"] = pd.to_numeric(
        raw.get("score", pd.Series(dtype=float)), errors="coerce"
    ).fillna(0.5).clip(0.0, 1.0)
    return result


# ── GP prepare / post-process ─────────────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    labels_str = ", ".join(sorted(_VALID_EMOTIONS))
    def _build(row):
        return (
            f"Identify the facial expression/emotion in this image. "
            f"Choose exactly one of: {labels_str}.\n\n"
            'Respond ONLY with JSON: {"emotion": "<label>", "score": <0.0-1.0>}'
        )
    df = df.copy()
    df["prompt"] = df.apply(_build, axis=1)
    df["system_message"] = (
        "You are a facial expression classifier. Return only valid JSON."
    )
    return df


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame, params: dict) -> pd.DataFrame:
    emotions, scores = [], []
    for resp in raw.get("response", pd.Series(dtype=str)).fillna(""):
        try:
            m = re.search(r"\{.*\}", str(resp), re.DOTALL)
            obj = json.loads(m.group(0)) if m else {}
            em = str(obj.get("emotion", "neutral")).lower()
            if em not in _VALID_EMOTIONS:
                em = "neutral"
            sc = max(0.0, min(1.0, float(obj.get("score", 0.5))))
        except Exception:
            em, sc = "neutral", 0.5
        emotions.append(em)
        scores.append(sc)
    result["emotion"] = emotions
    result["score"] = scores
    return result


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_image_face() -> PhysicalOperator:
    """Facial Expression Recognition: input image → (emotion, score).

    BinaryStage quality: non-null emotion label.
    Falls back to VisionLanguage LLM when no face is detected.
    """
    return PhysicalOperator(
        stages=[
            BinaryStage(
                role="specialized",
                backend=ResourceBackend(spec=FaceEmotion.default),
                input_col_map={"input": "image"},
                post_process_fn=_spec_post,
                output_col="emotion",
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
