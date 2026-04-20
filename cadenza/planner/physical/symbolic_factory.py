"""
planner/physical/symbolic_factory.py
────────────────────────────────────
SymbolicStageFactory — dynamically synthesizes a symbolic (code-based) stage.

Given an operator's data contract and the user instruction, generates a
Python function that handles trivial/deterministic cases without any ML model.
Inserted as Stage 0 (before the ML model stage) in the cascade.

Example: for "filter rows where price > 100", generates:
    def symbolic_fn(df): return df[df["price"] > 100]
"""
import logging
import re
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT_BINARY = """\
You write a lightweight symbolic (rule-based) Python function for a data operator.

Goal: handle EASY/DETERMINISTIC rows that don't need an ML model.
The function receives a pandas DataFrame and must return a DataFrame with a
"_symbolic_output" column:
  - Set to a non-None value (e.g. True, a label, a string) for rows you can
    CONFIDENTLY handle with simple rules (keyword matching, regex, numeric comparison).
  - Set to None for rows that need the ML model (ambiguous, complex, uncertain).

Rules:
- Use ONLY pandas/numpy/re. No ML, no external libs.
- Must be vectorized (no for loops, no apply with lambda).
- Handle NaN/None safely.
- Be CONSERVATIVE: only set output for rows you are VERY confident about.
  It's better to send uncertain rows to the ML model than to get them wrong.
- Also set the operator's output columns (e.g. label, score) for handled rows.

Output format (EXACTLY 2 fenced blocks):

```text
DESCRIPTION=<one-line description of what the symbolic stage handles>
```

```python
def symbolic_fn(df):
    import numpy as np
    import pandas as pd
    result = df.copy()
    result["_symbolic_output"] = None  # default: needs ML
    # ... your logic: set _symbolic_output to non-None for handled rows ...
    return result
```
"""

_SYSTEM_PROMPT_SCORE = """\
You write a lightweight symbolic (rule-based) Python function for a data operator.

Goal: compute a CHEAP HEURISTIC SCORE (0.0–1.0) that approximates what the ML model would produce.
The function receives a pandas DataFrame and must return a DataFrame with a
"_symbolic_score" column (float, 0.0–1.0).

This score is a continuous value — e.g. word overlap ratio, Jaccard similarity,
character n-gram overlap, normalized edit distance, etc.

Rules:
- Use ONLY pandas/numpy/re. No ML, no external libs.
- Must be vectorized (no for loops, no apply with lambda).
- Handle NaN/None safely.
- The score should correlate with the ML model's output (higher = more similar/relevant).
- Use cheap text heuristics: word overlap, set intersection, length ratio, etc.

Output format (EXACTLY 2 fenced blocks):

```text
DESCRIPTION=<one-line description of the heuristic>
```

```python
def symbolic_fn(df):
    import numpy as np
    import pandas as pd
    result = df.copy()
    result["_symbolic_score"] = 0.0  # default
    # ... your heuristic score logic ...
    return result
```
"""


def _drop_media_columns(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """Return a copy of ``df`` with image/audio-typed columns removed.

    Uses the same dtype-name heuristic as ``plan_validator`` so that
    ImageArray/AudioArray columns (and any extension dtype whose name
    contains "image"/"audio") are dropped. Without this filter, the
    symbolic-stage LLM sees ``ImageArray`` columns in the sample and
    emits ``df[col].str.contains(...)`` — pandas rejects that with
    "Can only use .str accessor with string values!", bombing every
    synthesis attempt.
    """
    if df is None or len(df) == 0:
        return df
    keep = []
    for col in df.columns:
        try:
            dtype_name = str(df[col].dtype).lower()
        except Exception:
            dtype_name = ""
        if "image" in dtype_name or "audio" in dtype_name:
            continue
        keep.append(col)
    return df[keep] if keep else df.iloc[:, :0]


class SymbolicStageFactory:
    """Synthesizes symbolic stage functions via LLM code generation."""

    def __init__(self, lm: Any, mode: str = "binary", max_retries: int = 3):
        self._lm = lm
        self._mode = mode  # "binary" or "score"
        self._max_retries = max_retries

    def synthesize(
        self,
        instruction: str,
        data_contract: str,
        sample_df: Optional[pd.DataFrame] = None,
    ) -> Optional[Callable]:
        """Generate a symbolic stage function.

        Returns a callable (df → df with _symbolic_score column),
        or None if synthesis fails.

        When the sample data is dominated by media (image/audio) columns we
        short-circuit synthesis. Text heuristics like word-overlap or
        keyword match are meaningless on ImageArray/AudioArray content,
        and the LLM tended to emit code like
        ``df["Image"].str.contains("elephant")`` that crashes at runtime
        with "Can only use .str accessor with string values!". Returning
        None here lets the caller skip the symbolic stage entirely — the
        cascade falls through to Stage 1 (specialized ML) + Stage 2 (LLM).
        """
        non_media_df = _drop_media_columns(sample_df)
        if sample_df is not None and not sample_df.empty and (non_media_df is None or non_media_df.empty or non_media_df.shape[1] == 0):
            logger.info(
                "[SymbolicFactory] Skipped synthesis: sample has only "
                "image/audio columns (no text heuristic possible)."
            )
            return None

        user_prompt = (
            f"Operator context:\n{data_contract}\n\n"
            f"User instruction: \"{instruction}\"\n\n"
        )
        if non_media_df is not None and not non_media_df.empty:
            sample_str = non_media_df.head(3).to_string(index=False)
            user_prompt += f"Sample data (first 3 rows, text columns only):\n{sample_str}\n\n"

        user_prompt += (
            "Write a symbolic function that handles easy/deterministic cases "
            "for this instruction. Set _symbolic_score=1.0 for rows the function "
            "can confidently handle, 0.0 for rows that need the ML model."
        )

        system_prompt = _SYSTEM_PROMPT_SCORE if self._mode == "score" else _SYSTEM_PROMPT_BINARY

        for attempt in range(self._max_retries):
            try:
                raw = self._lm.complete(system_prompt, user_prompt)
                fn = self._parse_and_verify(raw, sample_df)
                if fn is not None:
                    logger.info(
                        "[SymbolicFactory] Synthesis successful (attempt %d)",
                        attempt,
                    )
                    return fn
            except Exception as e:
                logger.warning(
                    "[SymbolicFactory] Attempt %d failed: %s", attempt, e,
                )

        logger.info("[SymbolicFactory] Synthesis failed after %d attempts", self._max_retries)
        return None

    def _parse_and_verify(
        self, raw: str, sample_df: Optional[pd.DataFrame]
    ) -> Optional[Callable]:
        """Parse LLM output and verify the function works."""
        # Extract python code block
        pattern = r"```python\s*(.*?)```"
        matches = re.findall(pattern, raw, re.DOTALL)
        if not matches:
            return None

        code = matches[-1].strip()
        if "def symbolic_fn" not in code:
            return None

        # Compile
        scope: dict = {}
        exec(code, {"__builtins__": __builtins__}, scope)
        fn = scope.get("symbolic_fn")
        if fn is None or not callable(fn):
            return None

        # Verify on sample data
        if sample_df is not None and not sample_df.empty:
            test_df = sample_df.head(3).copy()
            result = fn(test_df)
            if not isinstance(result, pd.DataFrame):
                return None

            if self._mode == "score":
                if "_symbolic_score" not in result.columns:
                    return None
                scores = result["_symbolic_score"]
                if scores.isna().any():
                    return None
                if not ((scores >= 0.0) & (scores <= 1.0)).all():
                    return None
                logger.info(
                    "[SymbolicFactory] Verified (score): mean=%.2f on %d rows",
                    float(scores.mean()), len(scores),
                )
            else:  # binary
                if "_symbolic_output" not in result.columns:
                    return None
                handled = result["_symbolic_output"].notna().sum()
                logger.info(
                    "[SymbolicFactory] Verified (binary): %d/%d rows handled",
                    int(handled), len(result),
                )

        return fn
