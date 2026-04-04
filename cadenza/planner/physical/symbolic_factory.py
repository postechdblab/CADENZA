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

_SYSTEM_PROMPT = """\
You write a lightweight symbolic (rule-based) Python function for a data operator.

Goal: handle EASY/DETERMINISTIC rows that don't need an ML model.
The function receives a pandas DataFrame and must return a DataFrame with a
"_symbolic_score" column (float, 0.0–1.0):
  - 1.0 = this row can be handled symbolically (high confidence)
  - 0.0 = this row needs ML model (uncertain, complex)

Rules:
- Use ONLY pandas/numpy/re. No ML, no external libs.
- Must be vectorized (no for loops, no apply with lambda).
- Handle NaN/None safely.
- Be CONSERVATIVE: only score 1.0 for rows you are very confident about.
  It's better to send uncertain rows to the ML model than to get them wrong.
- The function also sets output columns when confident (score=1.0).

Output format (EXACTLY 2 fenced blocks):

```text
DESCRIPTION=<one-line description of what the symbolic stage handles>
```

```python
def symbolic_fn(df):
    import numpy as np
    import pandas as pd
    result = df.copy()
    result["_symbolic_score"] = 0.0  # default: needs ML
    # ... your logic ...
    return result
```
"""


class SymbolicStageFactory:
    """Synthesizes symbolic stage functions via LLM code generation."""

    def __init__(self, lm: Any, max_retries: int = 3):
        self._lm = lm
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
        """
        user_prompt = (
            f"Operator context:\n{data_contract}\n\n"
            f"User instruction: \"{instruction}\"\n\n"
        )
        if sample_df is not None and not sample_df.empty:
            sample_str = sample_df.head(3).to_string(index=False)
            user_prompt += f"Sample data (first 3 rows):\n{sample_str}\n\n"

        user_prompt += (
            "Write a symbolic function that handles easy/deterministic cases "
            "for this instruction. Set _symbolic_score=1.0 for rows the function "
            "can confidently handle, 0.0 for rows that need the ML model."
        )

        for attempt in range(self._max_retries):
            try:
                raw = self._lm.complete(_SYSTEM_PROMPT, user_prompt)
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
            if "_symbolic_score" not in result.columns:
                return None
            scores = result["_symbolic_score"]
            if scores.isna().any():
                return None
            if not ((scores >= 0.0) & (scores <= 1.0)).all():
                return None
            n_symbolic = int((scores > 0.5).sum())
            logger.info(
                "[SymbolicFactory] Verified: %d/%d rows handled symbolically",
                n_symbolic, len(scores),
            )

        return fn
