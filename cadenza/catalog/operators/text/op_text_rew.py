"""
OpTextRew — Text Rewriting operator.

Bindings:  {"input": "string"}
Const params: instruction (string, rewriting instruction)
Outputs:   [content (string)]
op_type:   MAP

Stages:
  BinaryStage  (specialized)    : GrammarCorrection.default — T5 seq2seq grammar/style correction
  AlwaysStage  (general_purpose): TextGeneration.default    — LLM instruction-based rewrite
"""
from __future__ import annotations

import pandas as pd

from cadenza.catalog.physical_operator import (
    AlwaysStage,
    BinaryStage,
    PhysicalOperator,
    ResourceBackend,
)
from cadenza.resource.tasks import GrammarCorrection, TextGeneration


# ── specialized post-process ──────────────────────────────────────────────────

_GRAMMAR_KEYWORDS = frozenset([
    "grammar", "spelling", "typo", "correct", "proofread", "fix",
    "punctuation", "capitalize", "capitalise",
])


def _is_grammar_instruction(instruction: str) -> bool:
    """Check if the rewrite instruction is about grammar/spelling correction."""
    words = set(instruction.lower().split())
    return bool(words & _GRAMMAR_KEYWORDS)


def _spec_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Extract T5-corrected text → content.

    If the user instruction is NOT grammar-related, return None so the
    BinaryStage cascades to the LLM which can follow arbitrary instructions.
    """
    params = result.attrs.get("_params", {})
    instruction = str(params.get("instruction", ""))
    if not _is_grammar_instruction(instruction):
        # T5 grammar correction is irrelevant for this instruction → cascade to LLM
        result["content"] = None
        return result

    result["content"] = (
        raw.get("corrected_text", pd.Series(dtype=str))
        .fillna("")
        .str.strip()
    )
    return result


# ── GP prepare / post-process ─────────────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Build a simplified rewrite prompt as fallback."""
    params = df.attrs.get("_params", {})
    instruction = str(params.get("instruction", "Rewrite the following text to improve clarity."))

    def _build(row):
        return (
            f"{instruction}\n\n"
            f"Text: {row['input']}"
        )

    df = df.copy()
    df["prompt"] = df.apply(_build, axis=1)
    df["system_message"] = "You are a helpful text rewriter."
    return df


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Extract rewritten content from LLM response."""
    params = result.attrs.get("_params", {})
    result["content"] = (
        raw.get("response", pd.Series(dtype=str))
        .fillna("")
        .str.strip()
    )
    return result


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_text_rew() -> PhysicalOperator:
    """Text Rewriting: input text + instruction → rewritten content.

    BinaryStage quality: content column is non-null and non-empty.
    T5 handles grammar correction and simple reformulations cheaply.
    Falls back to LLM for complex instruction-driven rewrites that T5 cannot execute.
    """
    return PhysicalOperator(
        stages=[
            BinaryStage(
                role="specialized",
                backend=ResourceBackend(spec=GrammarCorrection.default),
                input_col_map={"input": "text"},
                post_process_fn=_spec_post,
                output_col="content",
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
