"""
OpAudioTextSim — Audio-Text cross-modal similarity operator.

Bindings:  {"audio": "audio", "query": "string"}
Outputs:   [score (float)]
op_type:   MAP

Stages:
  ScoreStage   (specialized)    : CLAP audio-text cosine similarity
  AlwaysStage  (general_purpose): LLM text generation (audio → ASR → text score)

Direct audio-text comparison without transcription intermediate step.
"""
from __future__ import annotations

import pandas as pd

from cadenza.catalog.physical_operator import (
    AlwaysStage,
    PhysicalOperator,
    ResourceBackend,
    ScoreStage,
)
from cadenza.resource.tasks import AudioTextSimilarity, TextGeneration


# ── specialized post-process ──────────────────────────────────────────────────

def _spec_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Extract score from CLAP output."""
    scores = []
    for sc in raw.get("score", pd.Series(dtype=float)):
        scores.append(float(sc) if sc is not None else 0.0)
    result["score"] = scores
    return result


# ── GP prepare / post-process ─────────────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Build LLM prompt for audio-text similarity scoring via ASR transcript."""
    df = df.copy()
    df["prompt"] = df["query"].apply(
        lambda q: (
            f"You are given an audio recording. Rate how well this audio matches "
            f"the following description on a scale of 0.0 to 1.0.\n"
            f'Description: "{q}"\n\n'
            f"Respond with ONLY a single number between 0.0 and 1.0."
        )
    )
    df["system_message"] = (
        "You are an audio-text relevance scorer. "
        "Return only a single float between 0.0 and 1.0."
    )
    return df


def _parse_score(text: str) -> float:
    """Extract a float from LLM response."""
    import re
    m = re.search(r"(\d+\.?\d*)", str(text))
    if m:
        val = float(m.group(1))
        return min(max(val, 0.0), 1.0)
    return 0.0


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Parse LLM numeric response."""
    scores = []
    for resp in raw.get("response", pd.Series(dtype=str)).fillna(""):
        scores.append(_parse_score(resp))
    result["score"] = scores
    return result


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_audio_text_sim() -> PhysicalOperator:
    """Audio-Text Similarity: audio + query text → score.

    Direct cross-modal comparison using CLAP.
    ScoreStage quality: CLAP sigmoid score.
    Falls back to LLM text generation when CLAP confidence is low.
    """
    return PhysicalOperator(
        stages=[
            ScoreStage(
                role="specialized",
                backend=ResourceBackend(spec=AudioTextSimilarity.default),
                input_col_map={"audio": "audio", "query": "query"},
                post_process_fn=_spec_post,
                score_col="score",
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
