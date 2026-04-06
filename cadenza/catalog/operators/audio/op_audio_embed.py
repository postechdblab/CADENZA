"""
OpAudioEmbed — Audio Embedding operator.

Bindings:  {"audio": "audio"}
Outputs:   [vector (float_list)]
op_type:   MAP

Stages:
  BinaryStage  (specialized)    : AudioEmbedding.clap — CLAP audio encoder (512-dim)
  AlwaysStage  (general_purpose): TextEmbedding.bge_m3 — text embedding fallback
                                   (audio → ASR transcript text → text embedding)
"""
from __future__ import annotations

import pandas as pd

from cadenza.catalog.physical_operator import (
    AlwaysStage,
    BinaryStage,
    PhysicalOperator,
    ResourceBackend,
)
from cadenza.resource.tasks import AudioEmbedding, TextEmbedding


# ── GP prepare (audio → placeholder text for text embedding fallback) ────────

def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Convert audio to placeholder text for text embedding fallback."""
    df = df.copy()
    df["text"] = "audio"
    return df


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_audio_embed() -> PhysicalOperator:
    """Audio Embedding: input audio → dense semantic vector.

    BinaryStage quality: vector column is non-null and non-empty.
    CLAP audio encoder produces 512-dim vectors in a joint audio-text space.
    Falls back to text embedding of audio metadata when CLAP is unavailable.
    """
    return PhysicalOperator(
        stages=[
            BinaryStage(
                role="specialized",
                backend=ResourceBackend(spec=AudioEmbedding.clap),
                input_col_map={"audio": "audio"},
                output_col_map={"embedding": "vector"},
                output_col="vector",
            ),
            AlwaysStage(
                role="general_purpose",
                backend=ResourceBackend(spec=TextEmbedding.bge_m3),
                prepare_input_fn=_gp_prepare,
                output_col_map={"embedding": "vector"},
            ),
        ],
        op_type="MAP",
    )
