"""
OpTextTox — Toxicity Detection operator.

Bindings:  {"input": "string"}
Outputs:   [is_toxic (bool), top_label (string), score (float)]
op_type:   MAP

Stages:
  BinaryStage  (specialized)    : TextClassification.Toxic.default — ToxicBERT 6-class detector
  AlwaysStage  (general_purpose): TextGeneration — LLM toxicity assessment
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
from cadenza.resource.tasks import TextClassification, TextGeneration


# ── specialized post-process ──────────────────────────────────────────────────

def _normalise_label(raw_label: str) -> str:
    """Normalise a toxicity label to UPPER_SNAKE_CASE."""
    return raw_label.strip().upper().replace("-", "_")


def _spec_post(raw: pd.DataFrame, result: pd.DataFrame, params: dict) -> pd.DataFrame:
    is_toxic_list, top_label_list, score_list = [], [], []
    for it, tl, sc in zip(
        raw.get("is_toxic", pd.Series(dtype=object)),
        raw.get("top_label", pd.Series(dtype=object)),
        raw.get("scores", pd.Series(dtype=object)),
    ):
        is_toxic_list.append(bool(it) if it is not None else False)
        raw_label = str(tl) if tl is not None else "non-toxic"
        norm_label = _normalise_label(raw_label)
        top_label_list.append(norm_label)
        # Extract score from scores dict using the original (un-normalised) key
        if isinstance(sc, dict) and raw_label in sc:
            score_list.append(float(sc[raw_label]))
        else:
            score_list.append(0.5)
    result["is_toxic"] = is_toxic_list
    result["top_label"] = top_label_list
    result["score"] = score_list
    return result


# ── GP prepare / post-process ─────────────────────────────────────────────────

_VALID_LABELS = frozenset(
    ["TOXIC", "SEVERE_TOXIC", "OBSCENE", "THREAT", "INSULT", "IDENTITY_HATE", "NON_TOXIC"]
)


def _gp_prepare(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    labels_str = ", ".join(sorted(_VALID_LABELS))
    def _build(row):
        return (
            "Analyse the following text for toxicity. "
            "Determine whether it is toxic (hate speech, threats, insults, obscenity, etc.).\n\n"
            f"Text: {row['input']}\n\n"
            f'Respond ONLY with JSON: {{"is_toxic": true/false, "top_label": "<one of: {labels_str}>", "score": <0.0-1.0>}}'
        )
    df = df.copy()
    df["prompt"] = df.apply(_build, axis=1)
    df["system_message"] = (
        "You are a content moderation system. Return only valid JSON."
    )
    return df


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame, params: dict) -> pd.DataFrame:
    is_toxic_list, top_label_list, score_list = [], [], []
    for resp in raw.get("response", pd.Series(dtype=str)).fillna(""):
        try:
            m = re.search(r"\{.*\}", str(resp), re.DOTALL)
            obj = json.loads(m.group(0)) if m else {}
            it = bool(obj.get("is_toxic", False))
            tl = _normalise_label(str(obj.get("top_label", "NON_TOXIC")))
            if tl not in _VALID_LABELS:
                tl = "NON_TOXIC"
            sc = max(0.0, min(1.0, float(obj.get("score", 0.5))))
        except Exception:
            it, tl, sc = False, "NON_TOXIC", 0.5
        is_toxic_list.append(it)
        top_label_list.append(tl)
        score_list.append(sc)
    result["is_toxic"] = is_toxic_list
    result["top_label"] = top_label_list
    result["score"] = score_list
    return result


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_text_tox() -> PhysicalOperator:
    """Toxicity Detection: input text → (is_toxic, top_label, score).

    BinaryStage quality: non-null top_label (ToxicBERT always produces a label).
    Falls back to LLM content moderation assessment.
    """
    return PhysicalOperator(
        stages=[
            BinaryStage(
                role="specialized",
                backend=ResourceBackend(spec=TextClassification.Toxic.default),
                input_col_map={"input": "text"},
                post_process_fn=_spec_post,
                output_col="top_label",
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
