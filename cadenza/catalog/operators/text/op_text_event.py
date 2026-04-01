"""
OpTextEvent — Event Extraction operator.

Bindings:  {"input": "string"}
Outputs:   [event_idx (int), event_type (string), role (string), argument (string), score (float)]
op_type:   FLAT_MAP

Stages:
  BinaryStage  (specialized)    : RelationExtraction.default — REBEL seq2seq (200+ relation types)
                                   Event-like relations filtered and mapped to event format.
  AlwaysStage  (general_purpose): TextGeneration — LLM JSON extraction

Intermediate column: _event_rows — list of dicts per input row.
  Each dict: {"event_idx": int, "event_type": str, "role": str, "argument": str, "score": float}
  None when no events found (quality = 0.0 for cascade).
"""
from __future__ import annotations

import re

import pandas as pd

from cadenza.catalog.operators._parse import parse_json_array
from cadenza.catalog.physical_operator import (
    AlwaysStage,
    BinaryStage,
    PhysicalOperator,
    ResourceBackend,
)
from cadenza.resource.tasks import RelationExtraction, TextGeneration

_EXPLODE_COL = "_event_rows"

# ── REBEL relation → (event_type, head_role, tail_role) ───────────────────────
# Wikidata property labels that correspond to events or event arguments.
# Relations not in this map are emitted as generic events (relation → event_type).

_REBEL_EVENT_MAP: dict[str, tuple[str, str, str]] = {
    "employer":              ("EMPLOYMENT",    "EMPLOYEE",     "EMPLOYER"),
    "employee":              ("EMPLOYMENT",    "EMPLOYER",     "EMPLOYEE"),
    "award received":        ("AWARD",         "RECIPIENT",    "AWARD"),
    "cause of death":        ("DEATH",         "DECEASED",     "CAUSE"),
    "participant":           ("PARTICIPATION", "EVENT",        "PARTICIPANT"),
    "organizer":             ("ORGANIZATION",  "ORGANIZER",    "EVENT"),
    "place of birth":        ("BIRTH",         "PERSON",       "LOCATION"),
    "place of death":        ("DEATH",         "PERSON",       "LOCATION"),
    "member of":             ("MEMBERSHIP",    "MEMBER",       "ORGANIZATION"),
    "founded by":            ("FOUNDING",      "ORGANIZATION", "FOUNDER"),
    "headquarters location": ("LOCATION_EVENT","ORGANIZATION", "LOCATION"),
    "owned by":              ("ACQUISITION",   "TARGET",       "ACQUIRER"),
    "subsidiary":            ("ACQUISITION",   "ACQUIRER",     "SUBSIDIARY"),
    "convicted of":          ("ARREST",        "PERSON",       "CHARGE"),
    "killed by":             ("DEATH",         "VICTIM",       "PERPETRATOR"),
    "spouse":                ("MARRIAGE",      "PERSON1",      "PERSON2"),
    "child":                 ("FAMILY",        "PARENT",       "CHILD"),
    "creator":               ("CREATION",      "CREATOR",      "ARTIFACT"),
    "manufacturer":          ("PRODUCTION",    "PRODUCT",      "MANUFACTURER"),
    "located in":            ("LOCATED_AT",    "ENTITY",       "LOCATION"),
}


def _rebel_triplets_to_events(triplets: list) -> list[dict]:
    """Convert REBEL triplets to event argument rows."""
    events: list[dict] = []
    eid = 0
    for t in triplets:
        if hasattr(t, "__dict__"):
            t = vars(t)
        if not isinstance(t, dict):
            continue
        head = str(t.get("head", "")).strip()
        relation = str(t.get("relation", "")).strip().lower()
        tail = str(t.get("tail", "")).strip()
        if not head or not tail or not relation:
            continue

        if relation in _REBEL_EVENT_MAP:
            event_type, head_role, tail_role = _REBEL_EVENT_MAP[relation]
        else:
            event_type = re.sub(r"[^A-Z0-9]+", "_", relation.upper()).strip("_")
            head_role, tail_role = "AGENT", "PATIENT"

        events.append({"event_idx": eid, "event_type": event_type, "role": head_role, "argument": head, "score": 0.9})
        events.append({"event_idx": eid, "event_type": event_type, "role": tail_role, "argument": tail, "score": 0.9})
        eid += 1
    return events


# ── specialized post-process ──────────────────────────────────────────────────

def _spec_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Convert REBEL triplets to event argument rows."""
    params = result.attrs.get("_params", {})
    rows = []
    for triplets in raw.get("triplets", pd.Series(dtype=object)):
        if not isinstance(triplets, list) or not triplets:
            rows.append(None)
            continue
        events = _rebel_triplets_to_events(triplets)
        rows.append(events if events else None)
    result[_EXPLODE_COL] = rows
    return result


# ── GP prepare / post-process ─────────────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Build LLM prompt for event extraction."""
    params = df.attrs.get("_params", {})
    def _build(row):
        return (
            "Extract all events from the following text. "
            "For each event argument, provide: event_idx (int), event_type, "
            "role (AGENT/PATIENT/LOCATION/OTHER), argument (text), score (0.0-1.0).\n\n"
            f"Text: {row['input']}\n\n"
            'Respond ONLY with a JSON array: [{"event_idx": 0, "event_type": "...", '
            '"role": "...", "argument": "...", "score": ...}, ...]'
        )
    df = df.copy()
    df["prompt"] = df.apply(_build, axis=1)
    df["system_message"] = (
        "You are a precise event extractor. Return only a valid JSON array."
    )
    return df


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Parse LLM JSON array of event arguments into list-of-dicts for explode_col."""
    params = result.attrs.get("_params", {})
    rows = []
    for resp in raw.get("response", pd.Series(dtype=str)).fillna(""):
        try:
            arr = parse_json_array(resp)
            if not isinstance(arr, list):
                arr = []
            filtered = [
                {
                    "event_idx": int(item.get("event_idx", 0)),
                    "event_type": str(item.get("event_type", "")),
                    "role": str(item.get("role", "OTHER")),
                    "argument": str(item.get("argument", "")),
                    "score": float(item.get("score", 0.5)),
                }
                for item in arr
                if isinstance(item, dict) and "argument" in item
            ]
            rows.append(filtered if filtered else None)
        except Exception:
            rows.append(None)
    result[_EXPLODE_COL] = rows
    return result


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_text_event() -> PhysicalOperator:
    """Event Extraction: input text → (event_idx, event_type, role, argument, score) rows.

    BinaryStage quality: non-null event list (0.0 when REBEL finds no relevant triplets).
    Falls back to LLM extraction for fine-grained event argument identification.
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
