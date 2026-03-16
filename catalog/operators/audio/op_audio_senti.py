"""
OpAudioSenti — Speech Emotion Recognition operator.

Bindings:  {"audio": "audio (file path, URL, or numpy array)"}
Outputs:   [emotion (string), score (float)]
op_type:   MAP

Stages:
  AlwaysStage (specialized): SpeechEmotion.default — Wav2Vec2 RAVDESS 8-class emotion model
"""
from __future__ import annotations

import pandas as pd

from cadenza.catalog.physical_operator import (
    AlwaysStage,
    PhysicalOperator,
    ResourceBackend,
)
from cadenza.resource.tasks import SpeechEmotion


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_audio_senti() -> PhysicalOperator:
    """Speech Emotion Recognition: audio → (emotion, score).

    Uses Wav2Vec2 fine-tuned on RAVDESS.
    Detects 8 emotions: angry, calm, disgust, fearful, happy, neutral, sad, surprised.
    """
    return PhysicalOperator(
        stages=[
            AlwaysStage(
                role="specialized",
                backend=ResourceBackend(spec=SpeechEmotion.default),
                input_col_map={"audio": "audio"},
            ),
        ],
        op_type="MAP",
    )
