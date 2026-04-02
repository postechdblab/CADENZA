"""
OpTextRelevance — Text Relevance judgment operator.

Bindings:   {"input": "string"}
Const params: query (string) — the relevance criterion
Outputs:    [relevant (bool), score (float)]
op_type:    MAP

Determines whether each input text is relevant to a given query/criterion.
Internally uses NLI: premise=input, hypothesis=query → ENTAILMENT means relevant.

Stages:
  ScoreStage   (specialized)    : NLI DeBERTa  premise/hypothesis → entailment score
  AlwaysStage  (general_purpose): TextGeneration  LLM JSON relevance judgment
"""
from __future__ import annotations

import pandas as pd

from cadenza.catalog.operators._parse import parse_bool, parse_json_object
from cadenza.catalog.physical_operator import (
    AlwaysStage,
    ScoreStage,
    PhysicalOperator,
    ResourceBackend,
)
from cadenza.resource.tasks import TextClassification, TextGeneration

# ── constants ─────────────────────────────────────────────────────────────────

_ENTAILMENT_LABELS = frozenset({"entailment", "ENTAILMENT"})


# ── specialized prepare / post-process ───────────────────────────────────────

def _spec_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Inject the query as the 'hypothesis' column for NLI model.

    If 'query' is a df column (from expression evaluation), use per-row values.
    Otherwise fall back to params dict (constant for all rows).
    """
    params = df.attrs.get("_params", {})
    df = df.copy()
    if "query" in df.columns:
        df["hypothesis"] = df["query"]
    else:
        df["hypothesis"] = params.get("query", "")
    return df


def _spec_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Map NLI output to relevant (bool) + score (float).

    ENTAILMENT → relevant=True, score=entailment confidence.
    CONTRADICTION/NEUTRAL → relevant=False, score=entailment confidence (low).

    The score is always the entailment confidence so that non-entailment
    rows receive a LOW quality signal and cascade to the LLM stage.
    Previously, non-entailment used ``1 - entail_score`` which gave
    high-confidence contradictions a HIGH score, causing the cascade to
    accept wrong NLI predictions without LLM verification.
    """
    params = result.attrs.get("_params", {})
    relevant_list = []
    score_list = []
    for label, scores_dict in zip(raw["label"], raw["scores"]):
        is_entail = str(label).lower() == "entailment"
        if isinstance(scores_dict, dict):
            entail_score = float(scores_dict.get("entailment", 0.5))
        else:
            entail_score = 0.5
        relevant_list.append(is_entail)
        # Always use entailment confidence: high = NLI confident about
        # relevance (accept); low = NLI not confident (cascade to LLM).
        score_list.append(entail_score)
    result["relevant"] = relevant_list
    result["score"] = score_list
    return result


# ── GP prepare / post-process ────────────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Build LLM prompt for relevance judgment.

    If 'query' is a df column (from expression evaluation), use per-row values.
    """
    params = df.attrs.get("_params", {})
    default_query = params.get("query", "")

    def _build(row):
        q = row.get("query", default_query) if "query" in df.columns else default_query
        return (
            f"Determine whether the following text is relevant to the criterion.\n"
            f"Criterion: {q}\n"
            f"Text: {row['input']}\n\n"
            'Respond ONLY with JSON: {"relevant": true/false, "score": <0.0-1.0>}'
        )

    df = df.copy()
    df["prompt"] = df.apply(_build, axis=1)
    df["system_message"] = (
        "You are a precise relevance judge. "
        "Return only valid JSON with relevant (boolean) and score (float) fields."
    )
    return df


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Parse LLM JSON response into relevant and score columns."""
    params = result.attrs.get("_params", {})
    relevants, scores = [], []
    for resp in raw.get("response", pd.Series(dtype=str)).fillna(""):
        try:
            obj = parse_json_object(resp)
            rel = parse_bool(obj.get("relevant", False))
            sc = float(obj.get("score", 0.5))
            sc = max(0.0, min(1.0, sc))
        except Exception:
            rel, sc = False, 0.5
        relevants.append(rel)
        scores.append(sc)
    result["relevant"] = relevants
    result["score"] = scores
    return result


# ── factory ──────────────────────────────────────────────────────────────────

def make_op_text_relevance() -> PhysicalOperator:
    """Text Relevance: (input, query) → relevant + confidence score.

    ScoreStage: NLI DeBERTa — maps input→premise, query→hypothesis.
    ENTAILMENT = relevant, score = entailment confidence.
    Falls back to LLM relevance judgment when confidence is low.
    """
    return PhysicalOperator(
        stages=[
            ScoreStage(
                role="specialized",
                backend=ResourceBackend(spec=TextClassification.NLI.default),
                input_col_map={"input": "premise"},
                prepare_input_fn=_spec_prepare,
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
