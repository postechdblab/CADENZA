"""
OpTextNER — Named Entity Recognition operator.

Bindings:  {"input": "string"}
Outputs:   [entity_type (string), mention_text (string), score (float)]
op_type:   FLAT_MAP

Stages:
  BinaryStage  (specialized)    : TokenClassification.NER.multilingual
  AlwaysStage  (general_purpose): TextGeneration — LLM JSON extraction

Intermediate column: _ner_rows — list of dicts per input row.
  Each dict: {"entity_type": str, "mention_text": str, "score": float}
  None when no entities found (quality = 0.0 for cascade).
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
from cadenza.resource.tasks import TokenClassification, TextGeneration

_EXPLODE_COL = "_ner_rows"


# ── specialized post-process ──────────────────────────────────────────────────

def _spec_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Convert NER entities list into list-of-dicts for explode_col."""
    params = result.attrs.get("_params", {})
    min_score = float(params.get("min_score", 0.0))
    rows = []
    for entities in raw.get("entities", pd.Series(dtype=object)):
        if not isinstance(entities, list) or len(entities) == 0:
            rows.append(None)
            continue
        filtered = []
        for e in entities:
            # Pydantic model or dict
            if hasattr(e, "__dict__"):
                e = vars(e)
            if isinstance(e, dict):
                sc = float(e.get("score", 0.0))
                if sc >= min_score:
                    filtered.append({
                        "entity_type": str(e.get("entity_group", e.get("entity_type", ""))).upper(),
                        "mention_text": str(e.get("word", e.get("mention_text", ""))),
                        "score": sc,
                    })
        rows.append(filtered if filtered else None)
    result[_EXPLODE_COL] = rows
    return result


# ── GP prepare / post-process ─────────────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Build LLM prompt for named entity recognition."""
    params = df.attrs.get("_params", {})
    def _build(row):
        return (
            "Extract all named entities from the following text. "
            "Return a JSON array of objects with keys: entity_type "
            "(PER, ORG, LOC, or MISC), mention_text (the entity text), "
            "score (confidence 0.0-1.0).\n\n"
            f"Text: {row['input']}\n\n"
            'Respond ONLY with a JSON array: [{"entity_type": "...", '
            '"mention_text": "...", "score": ...}, ...]'
        )
    df = df.copy()
    df["prompt"] = df.apply(_build, axis=1)
    df["system_message"] = (
        "You are a precise NER extractor. Return only a valid JSON array."
    )
    return df


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Parse LLM JSON array of entities into list-of-dicts for explode_col."""
    params = result.attrs.get("_params", {})
    rows = []
    for resp in raw.get("response", pd.Series(dtype=str)).fillna(""):
        try:
            arr = parse_json_array(resp)
            if not isinstance(arr, list):
                arr = []
            filtered = []
            for e in arr:
                if isinstance(e, dict) and "mention_text" in e:
                    filtered.append({
                        "entity_type": str(e.get("entity_type", "MISC")).upper(),
                        "mention_text": str(e.get("mention_text", "")),
                        "score": float(e.get("score", 0.5)),
                    })
            rows.append(filtered if filtered else None)
        except Exception:
            rows.append(None)
    result[_EXPLODE_COL] = rows
    return result


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_text_ner() -> PhysicalOperator:
    """Named Entity Recognition: input text → (entity_type, mention_text, score) rows.

    BinaryStage quality: non-null entity list (0.0 if no entities found).
    Falls back to LLM entity extraction when specialized model finds no entities.
    """
    return PhysicalOperator(
        stages=[
            BinaryStage(
                role="specialized",
                backend=ResourceBackend(spec=TokenClassification.NER.multilingual),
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
