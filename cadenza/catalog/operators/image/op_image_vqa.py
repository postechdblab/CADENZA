"""
OpImageVQA — Visual Question Answering operator.

Bindings:  {"input": "image (URL, path, or PIL Image)"}
Params:    question (str) — the question to answer about the image
Outputs:   [answer (string)]
op_type:   MAP

Stages:
  BinaryStage  (specialized)    : VisualQA.strong — BLIP-2 VQA
  AlwaysStage  (general_purpose): VisionLanguage.default — multimodal LLM
"""
from __future__ import annotations

import pandas as pd

from cadenza.catalog.physical_operator import (
    AlwaysStage,
    BinaryStage,
    PhysicalOperator,
    ResourceBackend,
)
from cadenza.resource.tasks import VisualQA, VisionLanguage


# ── specialized prepare ───────────────────────────────────────────────────────

def _spec_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Inject question from params as a column for BLIP-2."""
    params = df.attrs.get("_params", {})
    question = str(params.get("question", "What is in this image?"))
    df = df.copy()
    df["question"] = question
    return df


# ── GP prepare / post-process ─────────────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Build VisionLanguage prompt for visual question answering."""
    params = df.attrs.get("_params", {})
    question = str(params.get("question", "What is in this image?"))
    df = df.copy()
    df["prompt"] = f"Answer the following question about the image: {question}"
    df["system_message"] = "You are a precise visual question answering assistant. Provide a concise, accurate answer."
    return df


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Extract answer from VisionLanguage response."""
    params = result.attrs.get("_params", {})
    answers = []
    for resp in raw.get("response", pd.Series(dtype=str)).fillna(""):
        answer = str(resp).strip() or "Unknown."
        answers.append(answer)
    result["answer"] = answers
    return result


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_image_vqa() -> PhysicalOperator:
    """Visual Question Answering: input image + question (param) → answer string.

    BinaryStage quality: answer column is non-null and non-empty.
    BLIP-2 (VisualQA.strong) takes image + question and generates an answer.
    Falls back to VisionLanguage LLM for complex questions.
    """
    return PhysicalOperator(
        stages=[
            BinaryStage(
                role="specialized",
                backend=ResourceBackend(spec=VisualQA.strong),
                input_col_map={"input": "image"},
                prepare_input_fn=_spec_prepare,
                output_col_map={"text": "answer"},
                output_col="answer",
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
