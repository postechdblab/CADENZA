"""
OpAudioASR — Automatic Speech Recognition operator.

Bindings:  {"audio": "audio (file path, URL, or numpy array)"}
Outputs:   [seg_idx (int), start_sec (float), end_sec (float), text (string), score (float)]
op_type:   FLAT_MAP

Stages:
  AlwaysStage (specialized): SpeechRecognition.base — Whisper base ASR with timestamps

Intermediate column: _asr_rows — list of dicts per input row.
  Each dict: {"seg_idx": int, "start_sec": float, "end_sec": float, "text": str, "score": float}
  Returns a single full-transcript row when no chunk timestamps are available.
"""
from __future__ import annotations

import pandas as pd

from cadenza.catalog.physical_operator import (
    AlwaysStage,
    PhysicalOperator,
    ResourceBackend,
)
from cadenza.resource.tasks import SpeechRecognition

_EXPLODE_COL = "_asr_rows"


# ── specialized prepare ───────────────────────────────────────────────────────

def _asr_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Pass the `lang` param to WhisperInput as the `language` field."""
    params = df.attrs.get("_params", {})
    df = df.copy()
    lang = params.get("lang", "auto")
    df["language"] = None if lang == "auto" else str(lang)
    return df


# ── specialized post-process ──────────────────────────────────────────────────

def _asr_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Explode Whisper chunks into per-segment rows."""
    rows = []
    for text_val, chunks_val in zip(
        raw.get("text", pd.Series(dtype=str)).fillna(""),
        raw.get("chunks", pd.Series(dtype=object)),
    ):
        if isinstance(chunks_val, list) and len(chunks_val) > 0:
            segs = []
            for idx, chunk in enumerate(chunks_val):
                if not isinstance(chunk, dict):
                    continue
                ts = chunk.get("timestamp", [0.0, 0.0]) or [0.0, 0.0]
                start = float(ts[0]) if len(ts) > 0 and ts[0] is not None else 0.0
                end = float(ts[1]) if len(ts) > 1 and ts[1] is not None else start
                segs.append({
                    "seg_idx": idx,
                    "start_sec": start,
                    "end_sec": end,
                    "text": str(chunk.get("text", "")).strip(),
                    "score": 0.9,
                })
            rows.append(segs if segs else None)
        else:
            # No chunk timestamps — emit a single segment for the full transcript
            rows.append([{
                "seg_idx": 0,
                "start_sec": 0.0,
                "end_sec": 0.0,
                "text": str(text_val).strip(),
                "score": 0.9,
            }] if text_val else None)
    result[_EXPLODE_COL] = rows
    return result


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_audio_asr() -> PhysicalOperator:
    """Automatic Speech Recognition: audio → (seg_idx, start_sec, end_sec, text, score) rows.

    Uses Whisper base for transcription with segment-level timestamps.
    Supports 99 languages with optional forced-language param.
    """
    return PhysicalOperator(
        stages=[
            AlwaysStage(
                role="specialized",
                backend=ResourceBackend(spec=SpeechRecognition.base),
                input_col_map={"audio": "audio"},
                prepare_input_fn=_asr_prepare,
                post_process_fn=_asr_post,
            ),
        ],
        op_type="FLAT_MAP",
        explode_col=_EXPLODE_COL,
    )
