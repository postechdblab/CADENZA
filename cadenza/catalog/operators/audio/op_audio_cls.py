"""
OpAudioCls — Audio Classification operator.

Bindings:  {"audio": "audio (file path, URL, or numpy array)"}
Outputs:   [label (string), score (float)]
op_type:   MAP

Stages:
  AlwaysStage (specialized): AudioClassification.default — AST AudioSet 527-class classifier
"""
from __future__ import annotations

import pandas as pd

from cadenza.catalog.physical_operator import (
    AlwaysStage,
    PhysicalOperator,
    ResourceBackend,
)
from cadenza.resource.tasks import AudioClassification


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_audio_cls() -> PhysicalOperator:
    """Audio Classification: audio → (label, score).

    Uses Audio Spectrogram Transformer (AST) fine-tuned on AudioSet.
    Returns top-1 label from 527 sound categories.
    """
    return PhysicalOperator(
        stages=[
            AlwaysStage(
                role="specialized",
                backend=ResourceBackend(spec=AudioClassification.default),
                input_col_map={"audio": "audio"},
            ),
        ],
        op_type="MAP",
    )
