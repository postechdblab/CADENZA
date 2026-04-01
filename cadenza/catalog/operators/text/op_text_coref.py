"""
OpTextCoref — Coreference Resolution operator.

Bindings:  {"input": "string"}
Outputs:   [cluster_idx (int), mention_text (string), span_text (string)]
op_type:   FLAT_MAP

Stages:
  BinaryStage  (specialized)    : TokenClassification.Coref.default
  AlwaysStage  (general_purpose): TextGeneration — LLM JSON extraction

Intermediate column: _coref_rows — list of dicts per input row.
  Each dict: {"cluster_idx": int, "mention_text": str, "span_text": str}
  None when no clusters found (quality = 0.0 for cascade).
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

_EXPLODE_COL = "_coref_rows"


# ── specialized post-process ──────────────────────────────────────────────────

def _spec_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Convert coreference clusters into list-of-dicts for explode_col."""
    params = result.attrs.get("_params", {})
    rows = []
    for (clusters, text) in zip(
        raw.get("clusters", pd.Series(dtype=object)),
        result.get("input", pd.Series(dtype=str)).fillna(""),
    ):
        if not isinstance(clusters, list) or len(clusters) == 0:
            rows.append(None)
            continue
        mentions = []
        for cluster in clusters:
            # Pydantic model or dict
            if hasattr(cluster, "__dict__"):
                cluster = vars(cluster)
            if not isinstance(cluster, dict):
                continue
            cluster_id = int(cluster.get("id", len(mentions)))
            spans = cluster.get("spans", [])
            mention_strs = cluster.get("mentions", [])
            if isinstance(spans, list) and len(spans) > 0:
                for i, span in enumerate(spans):
                    if isinstance(span, (list, tuple)) and len(span) >= 2:
                        start, end = int(span[0]), int(span[1])
                        span_text = str(text)[start:end] if isinstance(text, str) else ""
                    else:
                        span_text = ""
                    mention = mention_strs[i] if isinstance(mention_strs, list) and i < len(mention_strs) else span_text
                    mentions.append({
                        "cluster_idx": cluster_id,
                        "mention_text": str(mention),
                        "span_text": span_text,
                    })
            elif isinstance(mention_strs, list):
                for mention in mention_strs:
                    mentions.append({
                        "cluster_idx": cluster_id,
                        "mention_text": str(mention),
                        "span_text": str(mention),
                    })
        rows.append(mentions if mentions else None)
    result[_EXPLODE_COL] = rows
    return result


# ── GP prepare / post-process ─────────────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Build LLM prompt for coreference resolution."""
    params = df.attrs.get("_params", {})
    def _build(row):
        return (
            "Identify all coreference clusters in the following text. "
            "For each cluster, list all mentions that refer to the same entity.\n\n"
            f"Text: {row['input']}\n\n"
            'Respond ONLY with a JSON array: [{"cluster_idx": 0, '
            '"mention_text": "...", "span_text": "..."}, ...]'
        )
    df = df.copy()
    df["prompt"] = df.apply(_build, axis=1)
    df["system_message"] = (
        "You are a precise coreference resolver. Return only a valid JSON array."
    )
    return df


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Parse LLM JSON array of coreference mentions into list-of-dicts."""
    params = result.attrs.get("_params", {})
    rows = []
    for resp in raw.get("response", pd.Series(dtype=str)).fillna(""):
        try:
            arr = parse_json_array(resp)
            if not isinstance(arr, list):
                arr = []
            filtered = []
            for item in arr:
                if isinstance(item, dict) and "mention_text" in item:
                    filtered.append({
                        "cluster_idx": int(item.get("cluster_idx", 0)),
                        "mention_text": str(item.get("mention_text", "")),
                        "span_text": str(item.get("span_text", item.get("mention_text", ""))),
                    })
            rows.append(filtered if filtered else None)
        except Exception:
            rows.append(None)
    result[_EXPLODE_COL] = rows
    return result


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_text_coref() -> PhysicalOperator:
    """Coreference Resolution: input text → (cluster_idx, mention_text, span_text) rows.

    BinaryStage quality: non-null cluster list (0.0 if no clusters found).
    Falls back to LLM coreference extraction when specialized model fails.
    """
    return PhysicalOperator(
        stages=[
            BinaryStage(
                role="specialized",
                backend=ResourceBackend(spec=TokenClassification.Coref.default),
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
