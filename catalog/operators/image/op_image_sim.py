"""
OpImageSim — Image-Image Semantic Similarity operator.

Bindings:  {"left": "image (URL, path, or PIL Image)",
            "right": "image (URL, path, or PIL Image)"}
Outputs:   [score (float)]
op_type:   MAP

Stages:
  AlwaysStage (specialized): ImageSimilarity.clip — CLIP ViT-B/32 cosine similarity
"""
from __future__ import annotations

import pandas as pd

from cadenza.catalog.physical_operator import (
    AlwaysStage,
    PhysicalOperator,
    ResourceBackend,
)
from cadenza.resource.tasks import ImageSimilarity


# ── specialized prepare ───────────────────────────────────────────────────────

def _spec_prepare(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    df = df.copy()
    df["image1"] = df["left"]
    df["image2"] = df["right"]
    return df


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_image_sim() -> PhysicalOperator:
    """Image-Image Similarity: (left, right) → cosine similarity score [0, 1].

    Uses CLIP ViT-B/32 to embed both images and returns cosine similarity.
    """
    return PhysicalOperator(
        stages=[
            AlwaysStage(
                role="specialized",
                backend=ResourceBackend(spec=ImageSimilarity.clip),
                prepare_input_fn=_spec_prepare,
            ),
        ],
        op_type="MAP",
    )
