"""
OpTextSum — Text Summarization operator.

Bindings:  {"input": "string"}
Const params: min_length (int, default 30), max_length (int, default 130)
Outputs:   [summary (string)]
op_type:   MAP

Stages:
  BinaryStage  (specialized)    : Summarization.default  — general-domain abstractive summarization
  AlwaysStage  (general_purpose): TextGeneration          — LLM summarization
"""
from __future__ import annotations

import pandas as pd

from cadenza.catalog.physical_operator import (
    AlwaysStage,
    BinaryStage,
    PhysicalOperator,
    ResourceBackend,
)
from cadenza.resource.tasks import Summarization, TextGeneration


# ── specialized prepare ───────────────────────────────────────────────────────

def _spec_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Inject min_length and max_length columns from params."""
    params = df.attrs.get("_params", {})
    min_len = int(params.get("min_length", 30))
    max_len = int(params.get("max_length", 130))
    df = df.copy()
    df["min_length"] = min_len
    df["max_length"] = max_len
    return df


# ── GP prepare / post-process ─────────────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Build LLM prompt for text summarization."""
    params = df.attrs.get("_params", {})
    max_len = int(params.get("max_length", 130))

    def _build(row):
        return (
            f"Summarize the following text in at most {max_len} words. "
            "Be concise and capture the key points.\n\n"
            f"Text: {row['input']}\n\n"
            "Summary:"
        )

    df = df.copy()
    df["prompt"] = df.apply(_build, axis=1)
    df["system_message"] = (
        "You are a precise text summarizer. "
        "Produce a concise, accurate summary."
    )
    return df


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Extract summary from LLM response."""
    params = result.attrs.get("_params", {})
    result["summary"] = (
        raw.get("response", pd.Series(dtype=str))
        .fillna("")
        .str.strip()
    )
    return result


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_text_sum() -> PhysicalOperator:
    """Text Summarization: input text → concise summary.

    BinaryStage quality: summary column is non-null and non-empty.
    Falls back to LLM summarization when specialized model fails.
    """
    return PhysicalOperator(
        stages=[
            BinaryStage(
                role="specialized",
                backend=ResourceBackend(spec=Summarization.default),
                input_col_map={"input": "text"},
                prepare_input_fn=_spec_prepare,
                output_col_map={"summary_text": "summary"},
                output_col="summary",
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
