"""
OpImageEmbed — Image Embedding operator.

Bindings:  {"input": "image (URL, path, or PIL Image)"}
Outputs:   [vector (float_list)]
op_type:   MAP

Stages:
  BinaryStage  (specialized)    : ImageEmbedding.clip — CLIP ViT-B/32 image encoder (512-dim)
  AlwaysStage  (general_purpose): TextEmbedding.multilingual — MiniLM multilingual fallback
                                   (image → BLIP-2 caption text → text embedding)

The CLIP image encoder produces true semantic image embeddings capturing visual content.
The GP fallback embeds the image column as text (metadata description) using a text model.
"""
from __future__ import annotations

import pandas as pd

from cadenza.catalog.physical_operator import (
    AlwaysStage,
    BinaryStage,
    PhysicalOperator,
    ResourceBackend,
)
from cadenza.resource.tasks import ImageEmbedding, TextEmbedding


# ── GP prepare (image → metadata text for text embedding fallback) ─────────────

def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Convert image to compact metadata text for text embedding fallback."""
    params = df.attrs.get("_params", {})
    def _img_to_text(img) -> str:
        try:
            from PIL import Image
            import numpy as np
            if not isinstance(img, Image.Image):
                return "image"
            w, h = img.size
            orientation = "landscape" if w > h else ("portrait" if h > w else "square")
            arr = np.array(img.convert("RGB").resize((16, 16)), dtype=float)
            r, g, b = arr[:, :, 0].mean(), arr[:, :, 1].mean(), arr[:, :, 2].mean()
            return f"image {w}x{h} {orientation} rgb=({r:.0f},{g:.0f},{b:.0f})"
        except Exception:
            return "image"

    df = df.copy()
    df["text"] = [_img_to_text(img) for img in df["input"]]
    return df


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_image_embed() -> PhysicalOperator:
    """Image Embedding: input image → dense semantic vector.

    BinaryStage quality: vector column is non-null and non-empty.
    CLIP image encoder produces 512-dim vectors capturing true visual semantics.
    Falls back to text embedding of image metadata when CLIP is unavailable.
    """
    return PhysicalOperator(
        stages=[
            BinaryStage(
                role="specialized",
                backend=ResourceBackend(spec=ImageEmbedding.clip),
                input_col_map={"input": "image"},
                output_col_map={"embedding": "vector"},
                output_col="vector",
            ),
            AlwaysStage(
                role="general_purpose",
                backend=ResourceBackend(spec=TextEmbedding.multilingual),
                prepare_input_fn=_gp_prepare,
                output_col_map={"embedding": "vector"},
            ),
        ],
        op_type="MAP",
    )
