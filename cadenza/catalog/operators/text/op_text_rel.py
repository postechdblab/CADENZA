"""
OpTextRel — Relation Extraction operator.

Bindings:  {"input": "string"}
Outputs:   [subject (string), predicate (string), object (string), score (float)]
op_type:   FLAT_MAP

Stages:
  BinaryStage  (specialized)    : RelationExtraction.default — REBEL seq2seq (200+ relation types)
  AlwaysStage  (general_purpose): TextGeneration — LLM JSON extraction

Intermediate column: _rel_rows — list of dicts per input row.
  Each dict: {"subject": str, "predicate": str, "object": str, "score": float}
  None when no relations found (quality = 0.0 for cascade).
"""
from __future__ import annotations

import pandas as pd

from cadenza.catalog.operators._parse import parse_json_array
from cadenza.catalog.physical_operator import (
    AlwaysStage,
    BinaryStage,
    PhysicalOperator,
    ResourceBackend,
)
from cadenza.resource.tasks import RelationExtraction, TextGeneration

_EXPLODE_COL = "_rel_rows"


# ── specialized post-process ──────────────────────────────────────────────────

def _spec_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Convert REBEL triplets to the standard _rel_rows format."""
    params = result.attrs.get("_params", {})
    rows = []
    for triplets in raw.get("triplets", pd.Series(dtype=object)):
        if not isinstance(triplets, list) or not triplets:
            rows.append(None)
            continue
        rels = []
        for t in triplets:
            if hasattr(t, "__dict__"):
                t = vars(t)
            if not isinstance(t, dict):
                continue
            head = str(t.get("head", "")).strip()
            tail = str(t.get("tail", "")).strip()
            relation = str(t.get("relation", "")).strip()
            if head and tail and relation:
                rels.append({
                    "subject": head,
                    "predicate": relation,
                    "object": tail,
                    "score": 0.9,  # REBEL does not emit per-triplet confidence
                })
        rows.append(rels if rels else None)
    result[_EXPLODE_COL] = rows
    return result


# ── GP prepare / post-process ─────────────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Build LLM prompt for relation extraction."""
    params = df.attrs.get("_params", {})
    def _build(row):
        return (
            "Extract all binary relations from the following text. "
            "Return a JSON array of objects with keys: subject, predicate, object, score.\n\n"
            f"Text: {row['input']}\n\n"
            'Respond ONLY with a JSON array: [{"subject": "...", "predicate": "...", '
            '"object": "...", "score": <0.0-1.0>}, ...]'
        )
    df = df.copy()
    df["prompt"] = df.apply(_build, axis=1)
    df["system_message"] = (
        "You are a precise relation extractor. Return only a valid JSON array."
    )
    return df


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Parse LLM JSON array of relations into list-of-dicts for explode_col."""
    params = result.attrs.get("_params", {})
    rows = []
    for resp in raw.get("response", pd.Series(dtype=str)).fillna(""):
        try:
            arr = parse_json_array(resp)
            if not isinstance(arr, list):
                arr = []
            filtered = [
                {
                    "subject": str(item.get("subject", "")),
                    "predicate": str(item.get("predicate", "")),
                    "object": str(item.get("object", "")),
                    "score": float(item.get("score", 0.5)),
                }
                for item in arr
                if isinstance(item, dict) and "subject" in item
            ]
            rows.append(filtered if filtered else None)
        except Exception:
            rows.append(None)
    result[_EXPLODE_COL] = rows
    return result


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_text_rel() -> PhysicalOperator:
    """Relation Extraction: input text → (subject, predicate, object, score) rows.

    BinaryStage quality: non-null relation list (empty when REBEL finds no triplets).
    Falls back to LLM JSON extraction when REBEL produces no results.
    """
    return PhysicalOperator(
        stages=[
            BinaryStage(
                role="specialized",
                backend=ResourceBackend(spec=RelationExtraction.default),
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
