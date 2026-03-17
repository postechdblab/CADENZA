"""
OpTextKeyphrase — Keyphrase Extraction operator.

Bindings:  {"input": "string"}
Outputs:   [keyphrase (string), score (float)]
op_type:   FLAT_MAP

Stages:
  BinaryStage  (specialized)    : TokenClassification.Keyphrase.default — KBIR NER-style extractor
  AlwaysStage  (general_purpose): TextGeneration — LLM JSON extraction

Intermediate column: _keyphrase_rows — list of dicts per input row.
  Each dict: {"keyphrase": str, "score": float}
  None when no keyphrases found.
"""
from __future__ import annotations

import json
import re

import pandas as pd

from cadenza.catalog.physical_operator import (
    AlwaysStage,
    BinaryStage,
    PhysicalOperator,
    ResourceBackend,
)
from cadenza.resource.tasks import TokenClassification, TextGeneration

_EXPLODE_COL = "_keyphrase_rows"


# ── specialized post-process ──────────────────────────────────────────────────

def _spec_post(raw: pd.DataFrame, result: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Convert keyphrases + scores lists into list-of-dicts for explode_col."""
    rows = []
    kp_series = raw.get("keyphrases", pd.Series(dtype=object))
    sc_series = raw.get("scores", pd.Series(dtype=object))
    for kps, scs in zip(kp_series, sc_series):
        if not isinstance(kps, list) or len(kps) == 0:
            rows.append(None)
            continue
        if not isinstance(scs, list):
            scs = [0.9] * len(kps)
        rows.append([
            {"keyphrase": str(k), "score": float(s)}
            for k, s in zip(kps, scs)
        ])
    result[_EXPLODE_COL] = rows
    return result


# ── GP prepare / post-process ─────────────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    def _build(row):
        return (
            "Extract the most important keyphrases from the following text. "
            "Return a JSON array of objects with keys: keyphrase (string), score (confidence 0.0-1.0).\n\n"
            f"Text: {row['input']}\n\n"
            'Respond ONLY with a JSON array: [{"keyphrase": "...", "score": ...}, ...]'
        )
    df = df.copy()
    df["prompt"] = df.apply(_build, axis=1)
    df["system_message"] = (
        "You are a keyphrase extraction system. Return only a valid JSON array."
    )
    return df


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame, params: dict) -> pd.DataFrame:
    rows = []
    for resp in raw.get("response", pd.Series(dtype=str)).fillna(""):
        try:
            m = re.search(r"\[.*\]", str(resp), re.DOTALL)
            arr = json.loads(m.group(0)) if m else []
            if not isinstance(arr, list):
                arr = []
            filtered = [
                {"keyphrase": str(e.get("keyphrase", "")), "score": float(e.get("score", 0.5))}
                for e in arr
                if isinstance(e, dict) and e.get("keyphrase")
            ]
            rows.append(filtered if filtered else None)
        except Exception:
            rows.append(None)
    result[_EXPLODE_COL] = rows
    return result


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_text_keyphrase() -> PhysicalOperator:
    """Keyphrase Extraction: input text → (keyphrase, score) rows.

    BinaryStage quality: non-null keyphrase list.
    Falls back to LLM extraction when KBIR finds no keyphrases.
    """
    return PhysicalOperator(
        stages=[
            BinaryStage(
                role="specialized",
                backend=ResourceBackend(spec=TokenClassification.Keyphrase.default),
                input_col_map={"input": "text"},
                post_process_fn=_spec_post,
                output_col=_EXPLODE_COL,
            ),
            AlwaysStage(
                role="general_purpose",
                backend=ResourceBackend(spec=TextGeneration.default),
                prepare_input_fn=_gp_prepare,
                post_process_fn=_gp_post,
            ),
        ],
        op_type="FLAT_MAP",
        explode_col=_EXPLODE_COL,
    )
