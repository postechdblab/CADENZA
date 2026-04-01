"""
OpImageCap — Image Captioning operator.

Bindings:  {"input": "image (URL, path, or PIL Image)"}
Outputs:   [caption (string)]
op_type:   MAP

Stages:
  BinaryStage  (specialized)    : ImageCaptioning.strong  — BLIP-2 (2.7B, richer captions)
  AlwaysStage  (general_purpose): VisionLanguage.default  — multimodal LLM
"""
from __future__ import annotations

import pandas as pd

from cadenza.catalog.physical_operator import (
    AlwaysStage,
    BinaryStage,
    PhysicalOperator,
    ResourceBackend,
)
from cadenza.resource.tasks import ImageCaptioning, VisionLanguage


# ── GP prepare / post-process ─────────────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Build VisionLanguage prompt for image captioning."""
    params = df.attrs.get("_params", {})
    df = df.copy()
    df["prompt"] = "Describe this image in detail. Be specific about the objects, people, setting, and any notable visual elements."
    df["system_message"] = "You are a precise image captioning assistant. Provide a clear, descriptive caption."
    return df


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Extract caption from VisionLanguage response."""
    params = result.attrs.get("_params", {})
    captions = []
    for resp in raw.get("response", pd.Series(dtype=str)).fillna(""):
        caption = str(resp).strip() or "An image."
        captions.append(caption)
    result["caption"] = captions
    return result


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_image_cap() -> PhysicalOperator:
    """Image Captioning: input image → descriptive caption string.

    BinaryStage quality: caption column is non-null and non-empty.
    Falls back to VisionLanguage LLM when BLIP-2 produces no caption.
    """
    return PhysicalOperator(
        stages=[
            BinaryStage(
                role="specialized",
                backend=ResourceBackend(spec=ImageCaptioning.strong),
                input_col_map={"input": "image"},
                output_col_map={"caption": "caption"},
                output_col="caption",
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
