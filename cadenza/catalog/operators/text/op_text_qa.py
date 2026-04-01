"""
OpTextQA — Extractive Question Answering operator.

Bindings:  {"input": "string"}
Const params: question (string)
Outputs:   [answer (string), evidence_text (string), score (float)]
op_type:   MAP

Stages:
  ScoreStage   (specialized)    : QuestionAnswering.extractive — context + question → answer
  AlwaysStage  (general_purpose): TextGeneration               — LLM JSON QA
"""
from __future__ import annotations

import pandas as pd

from cadenza.catalog.operators._parse import parse_json_object
from cadenza.catalog.physical_operator import (
    AlwaysStage,
    ScoreStage,
    PhysicalOperator,
    ResourceBackend,
)
from cadenza.resource.tasks import QuestionAnswering, TextGeneration


# ── specialized prepare / post-process ───────────────────────────────────────

def _spec_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Inject question column from params for extractive QA."""
    params = df.attrs.get("_params", {})
    question = str(params.get("question", ""))
    df = df.copy()
    df["question"] = question
    return df


def _spec_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Extract answer, evidence_text, and score from QA resource output."""
    params = result.attrs.get("_params", {})
    result["answer"] = (
        raw.get("answer", pd.Series(dtype=str))
        .fillna("")
        .astype(str)
    )
    result["evidence_text"] = (
        raw.get("context", pd.Series(dtype=str))
        .fillna("")
        .astype(str)
    )
    result["score"] = (
        pd.to_numeric(raw.get("score", pd.Series(dtype=float)), errors="coerce")
        .fillna(0.0)
        .clip(0.0, 1.0)
    )
    return result


# ── GP prepare / post-process ─────────────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Build LLM prompt for question answering."""
    params = df.attrs.get("_params", {})
    question = str(params.get("question", ""))

    def _build(row):
        return (
            f"Question: {question}\n"
            f"Passage:\n{row['input']}\n\n"
            "Extract the answer from the passage. "
            'Respond ONLY with JSON: {"answer": "...", "evidence_text": "...", "score": <0.0-1.0>}'
        )

    df = df.copy()
    df["prompt"] = df.apply(_build, axis=1)
    df["system_message"] = (
        "You are a careful QA assistant. "
        "Extract concise answers from the passage. Return only valid JSON."
    )
    return df


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Parse LLM JSON response into answer, evidence_text, score."""
    params = result.attrs.get("_params", {})
    answers, evidences, scores = [], [], []
    for resp in raw.get("response", pd.Series(dtype=str)).fillna(""):
        try:
            obj = parse_json_object(resp)
            ans = str(obj.get("answer", ""))
            ev = str(obj.get("evidence_text", obj.get("evidence", "")))
            sc = float(obj.get("score", 0.5))
            sc = max(0.0, min(1.0, sc))
        except Exception:
            ans, ev, sc = "", "", 0.0
        answers.append(ans)
        evidences.append(ev)
        scores.append(sc)
    result["answer"] = answers
    result["evidence_text"] = evidences
    result["score"] = scores
    return result


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_text_qa() -> PhysicalOperator:
    """Extractive QA: (input context + question param) → answer + evidence + score.

    ScoreStage quality: extractive QA model's confidence score.
    Falls back to LLM QA when confidence is low.
    """
    return PhysicalOperator(
        stages=[
            ScoreStage(
                role="specialized",
                backend=ResourceBackend(spec=QuestionAnswering.extractive),
                input_col_map={"input": "context"},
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
