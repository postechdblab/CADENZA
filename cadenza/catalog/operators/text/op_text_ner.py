"""
OpTextNER — Named Entity Recognition operator (open-vocabulary via GLiNER).

Bindings:  {"input": "string"}
Params:    labels — list of entity type names (e.g. ["PERSON", "ORGANIZATION"])
Outputs:   [entity_type (string), mention_text (string), score (float)]
op_type:   FLAT_MAP

Stages:
  ScoreStage   (specialized)    : GLiNER open-vocab NER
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
    ScoreStage,
    PhysicalOperator,
    ResourceBackend,
)
from cadenza.resource.tasks import TokenClassification, TextGeneration

_EXPLODE_COL = "_ner_rows"
_SCORE_COL = "_ner_avg_score"


# ── specialized prepare / post-process ────────────────────────────────────────

def _spec_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Inject candidate_labels from the labels param into the dataframe."""
    df = df.copy()
    labels_val = df["labels"].iloc[0] if "labels" in df.columns else "PERSON,ORGANIZATION,LOCATION"
    if isinstance(labels_val, str):
        labels_list = [l.strip() for l in labels_val.split(",")]
    elif isinstance(labels_val, list):
        labels_list = labels_val
    else:
        labels_list = ["PERSON", "ORGANIZATION", "LOCATION"]
    df["candidate_labels"] = [labels_list] * len(df)
    return df


def _spec_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Convert GLiNER entities into list-of-dicts for explode_col."""
    min_score = float(result["min_score"].iloc[0] if "min_score" in result.columns else 0.0)
    # Build candidate label set for enum enforcement
    labels_val = result["labels"].iloc[0] if "labels" in result.columns else []
    if isinstance(labels_val, str):
        candidate_labels = {l.strip().upper() for l in labels_val.split(",") if l.strip()}
    elif isinstance(labels_val, list):
        candidate_labels = {str(l).upper() for l in labels_val}
    else:
        candidate_labels = set()

    rows = []
    scores = []
    for entities in raw.get("entities", pd.Series(dtype=object)):
        if not isinstance(entities, list) or len(entities) == 0:
            rows.append(None)
            scores.append(0.0)
            continue
        filtered = []
        for e in entities:
            if hasattr(e, "__dict__"):
                e = vars(e)
            if isinstance(e, dict):
                sc = float(e.get("score", 0.0))
                if sc < min_score:
                    continue
                etype = str(e.get("label", e.get("entity_type", ""))).upper()
                # Enforce enum: drop if not in candidate labels
                if candidate_labels and etype not in candidate_labels:
                    continue
                filtered.append({
                    "entity_type": etype,
                    "mention_text": str(e.get("text", e.get("word", e.get("mention_text", "")))),
                    "score": sc,
                })
        if filtered:
            rows.append(filtered)
            scores.append(sum(f["score"] for f in filtered) / len(filtered))
        else:
            rows.append(None)
            scores.append(0.0)
    result[_EXPLODE_COL] = rows
    result[_SCORE_COL] = scores
    return result


# ── GP prepare / post-process ─────────────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Build LLM prompt for named entity recognition."""
    labels_val = df["labels"].iloc[0] if "labels" in df.columns else "PERSON, ORGANIZATION, LOCATION"
    if isinstance(labels_val, list):
        labels_str = ", ".join(labels_val)
    else:
        labels_str = str(labels_val)

    def _build(row):
        return (
            f"Extract all named entities from the following text. "
            f"Entity types to detect: {labels_str}. "
            f"Return a JSON array of objects with keys: entity_type "
            f"(one of {labels_str}), mention_text (the entity text), "
            f"score (confidence 0.0-1.0).\n\n"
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

    Uses GLiNER (open-vocab) as Stage 0 with user-specified entity labels.
    Falls back to LLM entity extraction when GLiNER confidence is low.
    """
    return PhysicalOperator(
        stages=[
            ScoreStage(
                role="specialized",
                backend=ResourceBackend(spec=TokenClassification.NER.gliner),
                input_col_map={"input": "text"},
                prepare_input_fn=_spec_prepare,
                post_process_fn=_spec_post,
                score_col=_SCORE_COL,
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
