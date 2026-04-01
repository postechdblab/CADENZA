"""
OpImageOCR — Optical Character Recognition operator.

Bindings:  {"input": "image (URL, path, or PIL Image)"}
Params:    mode (str, default="document") — "printed" | "handwritten" | "document"
Outputs:   [text (string)]
op_type:   MAP

Stages:
  BinaryStage  (specialized)    : OCR.Document.default — GOT-OCR2 (handles all modes)
  AlwaysStage  (general_purpose): VisionLanguage.default — multimodal LLM transcription
"""
from __future__ import annotations

import pandas as pd

from cadenza.catalog.physical_operator import (
    AlwaysStage,
    BinaryStage,
    PhysicalOperator,
    ResourceBackend,
)
from cadenza.resource.tasks import OCR, VisionLanguage


# ── GP prepare / post-process ─────────────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Build VisionLanguage prompt for OCR."""
    params = df.attrs.get("_params", {})
    mode = str(params.get("mode", "document"))
    mode_hint = {
        "printed": "printed text",
        "handwritten": "handwritten text",
        "document": "all text including tables, formulas, and structured content",
    }.get(mode, "all text")

    df = df.copy()
    df["prompt"] = (
        f"Extract all {mode_hint} visible in the image. "
        "Transcribe it exactly as it appears, preserving line breaks and formatting. "
        "If no text is present, respond with an empty string."
    )
    df["system_message"] = (
        "You are a precise OCR assistant. Transcribe all visible text exactly as it appears."
    )
    return df


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Extract transcribed text from VisionLanguage response."""
    params = result.attrs.get("_params", {})
    texts = []
    for resp in raw.get("response", pd.Series(dtype=str)).fillna(""):
        texts.append(str(resp).strip())
    result["text"] = texts
    return result


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_image_ocr() -> PhysicalOperator:
    """OCR: input image → extracted text string.

    BinaryStage quality: text column is non-null and non-empty.
    GOT-OCR2 (OCR.Document.default) handles printed text, handwritten text,
    tables, and mathematical formulas uniformly.
    Falls back to VisionLanguage LLM transcription.
    """
    return PhysicalOperator(
        stages=[
            BinaryStage(
                role="specialized",
                backend=ResourceBackend(spec=OCR.Document.default),
                input_col_map={"input": "image"},
                output_col_map={"text": "text"},
                output_col="text",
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
