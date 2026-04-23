"""
planner/physical/router/router_factory.py
───────────────────────────────────────────────────────
RouterFactory — synthesizes a data-aware router_fn for a PhysicalOperator.

router_fn signature: (df: pd.DataFrame) -> np.ndarray   (float[0,1] per row)

Higher score → row is "easy" → routed to an earlier (cheaper/specialized) stage.
Lower score  → row is "hard" → routed to the last (most expensive) stage.
"""
from __future__ import annotations

import logging
import re
import traceback
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from cadenza.common.llm_utils import generate_structure_with_retry

logger = logging.getLogger(__name__)


_ROUTER_SYSTEM_PROMPT = """\
You write vectorized pandas/numpy code for a Latent Scalar Router.

Goal

* We have N strategy functions, already ordered from cheapest -> most expensive.
* Generate:
  (1) extract_features(df): cheap, stable, vectorized features
  (2) score(features): scalar per row in [0,1]
* score is ONLY for ranking rows by "need for more expensive semantic capability".
* Downstream will cut by percentile/thresholds. Your job is to create a smooth, tie-light ordering with visible variance.

Core principle: Capability-Gap, not Syntax
* Do NOT treat syntactic proxies (raw length, punctuation, markup noise) as the main signal.
* Instead, infer the semantic task and the capability gap between strategies:
  * Read the operator's data contract (schema/types) and inspect strategy behavior.
  * Identify where cheaper strategies are systematically wrong but more expensive ones recover.
  * Design cheap proxy signals for "likelihood cheaper strategy is wrong".
* Think in terms of: "When does strategy i+1 add meaning that strategy i cannot?"

Critical design targets (prevent routing collapse)
* Variance first: the score must NOT collapse to near-constant values on typical batches.
  * Avoid overly tight scores that make routing impossible.
  * Avoid saturation near 0 or 1 for most rows.
* Tie minimization: reduce ties by using multiple continuous features (not booleans).
* Strategy-relative signal: features must correlate with failure modes of cheaper strategies, not generic "weird-looking text".

Feature guidelines (stable, cheap, variance-preserving)
* Use <= 5 features total; <= 2 regex-based features (Series.str.count/contains).
* Use >= 2 continuous magnitude features; avoid brittle flags and stepwise rules.
* Normalization must preserve spread:
  * Avoid over-normalization that drives most values to ~0.
  * Prefer word-based normalization for semantic cues:
    * word_count = s.str.count(r"\\w+").clip(lower=1)
    * use count / (1 + word_count) for negation/contrast/clause mixing
  * Use char-length only as a size feature with gentle scaling:
    * norm_len = log1p(char_len) / constant, then clip to [0,1]
* Approximate rare-token/entity reliance without token loops:
  * NO split into Python lists or per-row token iteration.
  * Use vectorized proxies via .str.count/.str.contains (e.g., long-token patterns, digit-mix, non-ascii mix, casing density) only when relevant.

Soft semantic cues (only when task/gap-relevant)
* mixed evidence / hedging / clause mixing
* negation / contrast
* pragmatics markers (if relevant)
* multilingual/code-switching (if relevant)
* entity/rare-token reliance (if relevant)
* Avoid "looks complex" cues that don't track semantic correctness.

Score shaping (gentle, monotone, anti-saturation)
* Compute raw >= 0 as a smooth combination of features (no bins, no if/else ladders).
* Use ONLY gentle monotone squashing to (0,1):
  * score = raw / (raw + k) with k in {1.0, 2.0} (preferred)
  * OR score = 1 - exp(-raw) only if raw stays small enough to avoid rapid saturation
* Preserve spread:
  * Scale/clip features so raw spans a useful range (not all tiny, not all huge).
  * Avoid transforms that push most rows near 0 or near 1.
* NO batch-quantile scaling. NO rank()/sort() in score().
* No global rescaling dependent on row order or indices.
* Optional: tiny deterministic jitter from stable row IDs (hash of an ID column), magnitude <= 1e-12, only to break residual ties.

Hard constraints (code)
* Vectorized only: NO for/while, NO df.apply(...), NO iterrows/itertuples
* Self-contained: only pandas/numpy/re
* Robust: handle NaNs and division-by-zero safely (fillna, clip, np.nan_to_num)

Forbidden patterns (common failure modes)
* NO per-row Python token processing:
  * NO s.str.split(...).apply(...)
  * NO list/loop token counting per row
* NO over-normalization for semantic markers:
  * Avoid dividing small counts by large char lengths; prefer word_count normalization.
* NO pandas math functions (pd.log1p, pd.exp — these don't exist):
  * Use np.log1p(), np.exp(), np.clip() instead.
* NO .str.encode() or .str.decode() — crash-prone on mixed dtypes.

I/O contract (MUST follow exactly)
* extract_features(df) -> Dict[str, vector]
  * non-empty dict
  * each value is pd.Series (preferred) or array/list convertible to Series
  * len(value) == len(df) for all keys (row-aligned)
  * do NOT return DataFrame / single Series / scalar / tuple
* score(features) -> pd.Series (preferred) or array/list
  * length == len(df)
  * MUST be finite; then clipped to [0,1] (no NaN/inf)

Schema & dtype safety (MUST)
* Assume each column has a stable dtype across rows.
* Infer which columns you read from via:
  (a) operator data contract and (b) strategy code usage.

Column allowlist (HARD RULE — do not violate)
* The operator's data contract lists the EXACT set of df columns under
  "df columns (the ONLY names valid inside df[...])". NEVER access any
  other column name from `df`.
* Items listed as "Literal (const) params" are scalar config values, NOT
  dataframe columns. Writing `df["predicates"]` / `df["question"]` /
  `df["K"]` etc. when the name is literal is a KeyError at runtime.
* If you need to reference a literal-param concept as a feature, either
  ignore it (router signals are row-level proxies, not literal inputs)
  or derive it from the actual row-level columns (bindings) instead.

ABSOLUTE RULE (Pandas .str)
- NEVER write: is_str & col.str.startswith(...)
  `.str` accessor is evaluated before masking and can crash on mixed/non-string dtypes.
- If you need string features, first prove the Series is string-dtype, then operate on a safe string series `s`.

SAFE STRING TEMPLATE (ONLY for declared text columns)
    col = df["<text_col>"]
    if str(col.dtype) not in ("object", "string", "string[python]", "string[pyarrow]"):
        # Non-text column: DO NOT touch .str at all
        return zeros_for_all_string_features
    s = col.fillna("").astype(str)  # safe conversion, handles None/NaN
    # now you may use s.str.contains / s.str.len / etc.

IMAGE / NON-TEXT COLUMN RULE
* For columns with dtype "image" or non-text payloads (PIL.Image, bytes, ndarray):
  DO NOT use `.str` on those columns.
* Images are ALREADY loaded as PIL.Image objects in the DataFrame — you CAN and SHOULD
  extract cheap metadata features directly:
    from PIL import Image as PILImage
    def _img_features(col):
        widths, heights, brightness = [], [], []
        for img in col:
            if isinstance(img, PILImage.Image):
                w, h = img.size
                widths.append(w)
                heights.append(h)
                # Mean brightness: cheap (resize to 1x1)
                try:
                    brightness.append(img.resize((1,1)).getpixel((0,0))[0] / 255.0 if img.mode == 'RGB' else 0.5)
                except Exception:
                    brightness.append(0.5)
            else:
                widths.append(0); heights.append(0); brightness.append(0.5)
        return widths, heights, brightness
  Use: aspect ratio (w/h), normalized size (log(w*h)), brightness, mode (RGB vs grayscale).
  These are O(1) per image — no pixel-level computation needed.
* For TEXT columns that coexist with image columns: you CAN and SHOULD extract
  text features normally (length, complexity, etc.) using the SAFE STRING TEMPLATE.

Cost rule
* Router features must be cheap: no network/disk IO, no model inference.
* PIL Image metadata (.size, .mode, resize(1,1)) is cheap — use it.
* Text columns are always cheap to process — use them freely.

Output format (MUST be EXACTLY 3 fenced blocks; nothing else)

1. router_name block:
```text
ROUTER_NAME=<a short descriptive name>
```

2. feature_extractor_code block:

```python
# FEATURE_EXTRACTOR_CODE
def extract_features(df):
    ...
```

3. scoring_fn_code block:

```python
# SCORING_FN_CODE
def score(features):
    ...
```

Output length limits (avoid truncation)
* Keep total output under ~80 lines.
* Do NOT include a mock data block — verification data is auto-generated.
* Do NOT include extra triple backticks inside code (even in strings/comments).
"""

_ROUTER_USER_PROMPT_TEMPLATE = """\
Synthesize a Latent Scalar Router for routing among ordered strategies.
Strategy 0 is cheapest/weakest; Strategy N is most expensive/strongest.

[Operator Data Contract]
{data_contract}

[Target Strategies] (strictly ordered)
{strategies_block}

Output format MUST follow the 3-block rule described in the system prompt.
"""


class RouterFactory:
    """Synthesizes a data-aware router_fn callable for a PhysicalOperator.

    The returned router_fn has signature: (df: pd.DataFrame) -> np.ndarray
    where the array contains float values in [0, 1], one per row.
    """

    # ── Mock data synthesis from data contract ────────────────────────────────

    _N_MOCK_ROWS = 8

    @staticmethod
    def _synthesize_mock_df(bindings: Optional[Dict[str, str]] = None) -> pd.DataFrame:
        """Build a mock DataFrame from operator bindings with correct dtypes.

        This replaces LLM-generated mock data — ensures verification runs
        against the same dtypes that will appear in production.

        Includes edge cases: None/NaN, empty strings, long text, varied image
        sizes/modes, non-ascii, HTML, URLs.
        """
        n = RouterFactory._N_MOCK_ROWS
        if not bindings:
            return pd.DataFrame({"_dummy": list(range(n))})

        cols: Dict[str, list] = {}
        for slot, dtype in bindings.items():
            if dtype == "image":
                try:
                    from PIL import Image
                    cols[slot] = [
                        Image.new("RGB", (64, 64), (200, 100, 50)),
                        Image.new("RGB", (128, 96), (50, 200, 100)),
                        Image.new("RGB", (32, 32), (100, 50, 200)),
                        Image.new("RGBA", (256, 256), (0, 0, 0, 128)),
                        Image.new("L", (64, 64), 128),           # grayscale
                        None,                                     # missing
                        Image.new("RGB", (80, 60), (128, 128, 128)),
                        Image.new("RGB", (640, 480), (255, 0, 0)),
                    ][:n]
                except ImportError:
                    cols[slot] = [None] * n
            elif dtype in ("string", "text"):
                cols[slot] = [
                    "hello world",
                    "A much longer sentence with several words for testing variance.",
                    "",
                    None,
                    "Números, café, naïve — non-ascii text",
                    "http://example.com/page?q=test&lang=en",
                    "<p>HTML-like <b>content</b> with tags</p>",
                    "x" * 500,                                    # long text
                ][:n]
            elif dtype == "float":
                cols[slot] = [0.1, 0.5, 0.9, 0.0, 1.0, None, 0.33, 0.77][:n]
            elif dtype == "int":
                cols[slot] = [1, 5, 10, 0, 100, None, 42, 999][:n]
            elif dtype == "bool":
                cols[slot] = [True, False, True, False, True, None, False, True][:n]
            elif dtype == "audio":
                cols[slot] = [b"\x00" * 100, b"\xff" * 200, None,
                              b"\x00" * 50, b"\xff" * 100, b"\x00" * 300,
                              None, b"\x00" * 150][:n]
            else:
                cols[slot] = [f"val_{i}" for i in range(n)]

        return pd.DataFrame(cols)

    @staticmethod
    def create_random(op_name: str = "") -> Callable:
        """Return a random router_fn (uniform random in [0,1] per row)."""
        def router_fn(df: pd.DataFrame) -> np.ndarray:
            return np.random.random(len(df))
        return router_fn

    @staticmethod
    def create_generative(
        lm: Any,
        data_contract: str,
        *,
        stage_names: Optional[List[str]] = None,
        bindings: Optional[Dict[str, str]] = None,
        max_outer_retries: int = 5,
        max_parse_retries: int = 3,
    ) -> Callable:
        """Synthesize a data-aware router_fn via LLM.

        The LLM generates ``extract_features(df)`` and ``score(features)``
        functions. After verification, they are compiled and returned as a
        closure: ``lambda df: score(extract_features(df))``.

        Falls back to ``create_random()`` if synthesis fails after all retries.

        Args:
            lm            : Any object with ``complete(system: str, user: str) -> str``.
            data_contract : Human-readable description of the operator (name,
                            modality, bindings, outputs).
            stage_names   : Optional ordered list of stage role names
                            (e.g. ["specialized", "general_purpose"]).
                            Used to build the strategies block in the prompt.
        """
        try:
            router_name, feat_code, score_code = RouterFactory._synthesize_logic(
                lm=lm,
                data_contract=data_contract,
                stage_names=stage_names or [],
                bindings=bindings,
                max_outer_retries=max_outer_retries,
                max_parse_retries=max_parse_retries,
            )
            scope: Dict[str, Any] = {"pd": pd, "np": np, "re": re}
            exec(feat_code, scope)   # noqa: S102
            exec(score_code, scope)  # noqa: S102
            extract_features = scope["extract_features"]
            score_fn = scope["score"]

            def router_fn(df: pd.DataFrame) -> np.ndarray:
                return np.asarray(score_fn(extract_features(df)), dtype=float).clip(0.0, 1.0)

            return router_fn

        except Exception as e:
            logger.error(
                "[RouterFactory] Generative creation failed (%s). Falling back to Random Router.",
                e, exc_info=True,
            )
            return RouterFactory.create_random()

    # ── Synthesis loop ────────────────────────────────────────────────────────

    @staticmethod
    def _synthesize_logic(
        lm: Any,
        data_contract: str,
        stage_names: List[str],
        *,
        bindings: Optional[Dict[str, str]] = None,
        max_outer_retries: int,
        max_parse_retries: int,
    ) -> Tuple[str, str, str]:
        strategies_block = RouterFactory._format_strategies_block(stage_names)

        user_prompt = _ROUTER_USER_PROMPT_TEMPLATE.format(
            data_contract=data_contract,
            strategies_block=strategies_block,
        )

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": _ROUTER_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        mock_df = RouterFactory._synthesize_mock_df(bindings)
        last_response_text: Optional[str] = None

        for attempt in range(max_outer_retries):
            try:
                parsed, response_text = generate_structure_with_retry(
                    lm=lm,
                    messages=[m.copy() for m in messages],
                    parser_func=RouterFactory._parse_router_blocks,
                    max_retries=max_parse_retries,
                )
                last_response_text = response_text

                router_name = str(parsed.get("router_name") or "GenerativeLatentScalarRouter")
                feat_code = str(parsed.get("feature_extractor_code") or "")
                score_code = str(parsed.get("scoring_fn_code") or "")

                if not feat_code or not score_code:
                    raise ValueError(
                        "Missing required blocks: "
                        "feature_extractor_code/scoring_fn_code"
                    )

                logger.info(
                    "[RouterFactory] Verifying router code (Attempt %d/%d)...",
                    attempt + 1, max_outer_retries,
                )
                ok, report = RouterFactory._verify_router_code(
                    feat_code=feat_code,
                    score_code=score_code,
                    mock_df=mock_df,
                )

                if ok:
                    logger.info("[RouterFactory] Verification successful.")
                    return router_name, feat_code, score_code

                logger.warning("[RouterFactory] Verification failed.\n%s", report)
                feedback = (
                    "Your generated output failed verification.\n\n"
                    f"[Error Report]\n{report}\n\n"
                    "Fix the code and STRICTLY follow the 3-block output format:\n"
                    "(1) ```text ROUTER_NAME=...```\n"
                    "(2) ```python def extract_features(df): ...```\n"
                    "(3) ```python def score(features): ...```\n"
                    "Return EXACTLY those 3 blocks and nothing else."
                )

            except Exception as e:
                logger.error(
                    "[RouterFactory] Synthesis attempt crashed: %s", e, exc_info=True,
                )
                feedback = (
                    "An exception occurred while parsing/verifying your output.\n\n"
                    f"[Exception]\n{type(e).__name__}: {e}\n\n"
                    "Return EXACTLY 3 fenced code blocks and nothing else, "
                    "in the required order."
                )

            if last_response_text is not None:
                messages.append({"role": "assistant", "content": last_response_text})
            messages.append({"role": "user", "content": feedback})

        raise RuntimeError("Router synthesis failed after max retries.")

    # ── Prompt helpers ────────────────────────────────────────────────────────

    @staticmethod
    def _format_strategies_block(stage_names: List[str]) -> str:
        if not stage_names:
            return "[No strategies provided — generate generic capability-gap features]"
        lines: List[str] = []
        for i, name in enumerate(stage_names):
            lines.append(f"[Strategy {i}] {name}")
        return "\n".join(lines)

    # ── Parsing: 4 fenced blocks ──────────────────────────────────────────────

    @staticmethod
    def _parse_router_blocks(text: str) -> Dict[str, Any]:
        blocks = RouterFactory._extract_fenced_blocks(text)

        if len(blocks) < 3:
            raise ValueError(
                f"Expected at least 3 fenced code blocks, got {len(blocks)}."
            )

        # Take first 3 blocks (ignore extra blocks like leftover mock_data)
        (lang0, b0), (lang1, b1), (lang2, b2) = blocks[:3]
        lang0 = (lang0 or "").lower()
        lang1 = (lang1 or "").lower()
        lang2 = (lang2 or "").lower()

        if lang0 not in ("text", ""):
            raise ValueError(
                "Block #1 must be ```text ...``` containing ROUTER_NAME=..."
            )

        m = re.search(r"(?m)^\s*ROUTER_NAME\s*=\s*(.+?)\s*$", b0.strip())
        if not m:
            raise ValueError("Block #1 must contain a line: ROUTER_NAME=<name>")

        router_name = m.group(1).strip()
        if not router_name:
            raise ValueError("ROUTER_NAME is empty.")

        if lang1 not in ("python", "py", ""):
            raise ValueError("Block #2 must be ```python ...``` for extract_features(df).")
        if lang2 not in ("python", "py", ""):
            raise ValueError("Block #3 must be ```python ...``` for score(features).")

        feat_code = b1.strip()
        score_code = b2.strip()

        if "def extract_features" not in feat_code:
            raise ValueError("Block #2 must define `def extract_features(df):`")
        if "def score" not in score_code:
            raise ValueError("Block #3 must define `def score(features):`")

        return {
            "router_name": router_name,
            "feature_extractor_code": feat_code,
            "scoring_fn_code": score_code,
        }

    @staticmethod
    def _extract_fenced_blocks(text: str) -> List[Tuple[Optional[str], str]]:
        if not text:
            return []
        pattern = r"```([a-zA-Z0-9_+-]*)\s*\r?\n(.*?)(?:\r?\n)?```[ \t]*"
        matches = re.findall(pattern, text, flags=re.DOTALL)
        out: List[Tuple[Optional[str], str]] = []
        for lang, body in matches:
            out.append((lang.strip() or None, body))
        return out

    # ── Verification ──────────────────────────────────────────────────────────

    @staticmethod
    def _verify_router_code(
        feat_code: str,
        score_code: str,
        mock_df: Optional[pd.DataFrame] = None,
        mock_code: Optional[str] = None,
    ) -> Tuple[bool, str]:
        scope: Dict[str, Any] = {"pd": pd, "np": np, "re": re}

        static_ok, static_report = RouterFactory._static_safety_checks(
            feat_code, score_code, mock_code or ""
        )
        if not static_ok:
            return False, static_report

        def _run_once(df_test: pd.DataFrame, label: str) -> Tuple[bool, str]:
            try:
                n_rows = len(df_test)

                features = scope["extract_features"](df_test)
                if not isinstance(features, dict):
                    return False, (
                        f"[{label}] extract_features must return dict; "
                        f"got {type(features)}."
                    )
                if not features:
                    return False, (
                        f"[{label}] extract_features returned empty dict; "
                        "must return at least 1 feature."
                    )

                for k, v in features.items():
                    if isinstance(v, (pd.Series, np.ndarray, list)):
                        vv = pd.Series(v) if not isinstance(v, pd.Series) else v
                    else:
                        return False, (
                            f"[{label}] Feature '{k}' must be pd.Series/np.ndarray/list; "
                            f"got {type(v)}."
                        )
                    if len(vv) != n_rows:
                        return False, (
                            f"[{label}] Feature '{k}' length ({len(vv)}) "
                            f"!= len(df) ({n_rows})."
                        )

                scores = scope["score"](features)
                if isinstance(scores, pd.Series):
                    scores_arr = scores.to_numpy()
                elif isinstance(scores, np.ndarray):
                    scores_arr = scores
                elif isinstance(scores, list):
                    scores_arr = np.array(scores)
                else:
                    return False, (
                        f"[{label}] score(features) must return pd.Series/np.ndarray/list; "
                        f"got {type(scores)}."
                    )

                if len(scores_arr) != n_rows:
                    return False, (
                        f"[{label}] Score length ({len(scores_arr)}) "
                        f"!= len(df) ({n_rows})."
                    )

                if np.isnan(scores_arr).any():
                    return False, (
                        f"[{label}] Scores contain NaN; fill/guard missing values."
                    )

                mn = float(np.min(scores_arr))
                mx = float(np.max(scores_arr))
                if (scores_arr < -1e-3).any() or (scores_arr > 1.0 + 1e-3).any():
                    return False, (
                        f"[{label}] Scores must be in [0,1]. "
                        f"Observed range: [{mn}, {mx}]"
                    )

                return True, "Success"

            except Exception:
                return False, f"[{label}] Runtime crash:\n" + traceback.format_exc()

        try:
            # Use pre-synthesized mock_df if provided, otherwise fall back to mock_code
            if mock_df is not None:
                df = mock_df
            elif mock_code:
                exec(mock_code, scope)   # noqa: S102
                if "df" not in scope or not isinstance(scope["df"], pd.DataFrame):
                    return False, "mock_data_code must define a pandas DataFrame named 'df'."
                df = scope["df"]
            else:
                return False, "No mock data provided for verification."
            if df.empty:
                return False, "Mock DataFrame is empty."

            exec(feat_code, scope)   # noqa: S102
            if "extract_features" not in scope or not callable(scope["extract_features"]):
                return False, "feature_extractor_code must define callable extract_features(df)."

            exec(score_code, scope)  # noqa: S102
            if "score" not in scope or not callable(scope["score"]):
                return False, "scoring_fn_code must define callable score(features)."

            ok, msg = _run_once(df, "mock_df")
            if not ok:
                return False, msg

            # Stress test: non-contiguous index (simulates bind rename + iloc)
            # Real execution often has index [0,2,5,7,...] after filtering/slicing
            if len(df) >= 4:
                stress_df = df.iloc[[0, 2, 1, 3]].copy()  # shuffle + non-contiguous
                ok2, msg2 = _run_once(stress_df, "stress_df")
                if not ok2:
                    return False, msg2

            # Routing collapse check: near-constant scores make cascade useless
            features = scope["extract_features"](df)
            scores = np.asarray(scope["score"](features), dtype=float).clip(0.0, 1.0)
            if len(scores) >= 3 and np.std(scores) < 0.001:
                return False, (
                    "[mock_df] Score variance too low "
                    f"(std={np.std(scores):.4f}). "
                    "Scores are near-constant — router will collapse to uniform routing. "
                    "Redesign features to produce more spread across rows."
                )

            return True, "Success"

        except Exception:
            return False, "Runtime crash:\n" + traceback.format_exc()

    @staticmethod
    def _static_safety_checks(
        feat_code: str, score_code: str, mock_code: str
    ) -> Tuple[bool, str]:
        combined = "\n".join([feat_code, score_code])

        banned_patterns = [
            (r"\.iterrows\s*\(", "Use of iterrows() is not allowed."),
            (r"\.itertuples\s*\(", "Use of itertuples() is not allowed."),
            (r"axis\s*=\s*1", "Row-wise operations (axis=1) are not allowed."),
        ]

        hits: List[str] = []
        for pat, msg in banned_patterns:
            if re.search(pat, combined):
                hits.append(msg)

        if "def extract_features" not in feat_code:
            hits.append("feature_extractor_code must contain `def extract_features(df):`.")
        if "def score" not in score_code:
            hits.append("scoring_fn_code must contain `def score(features):`.")
        # Allow .str usage only inside a guarded block (is_string_dtype check).
        # The system prompt instructs the LLM to use the SAFE STRING TEMPLATE.
        # We ban UNGUARDED .str usage (no is_string_dtype guard nearby).
        if re.search(r"\.str\.", feat_code):
            # Require either dtype check or fillna("").astype(str) guard
            has_guard = (
                re.search(r"is_string_dtype|str\(.*\.dtype\)|\.fillna\(.*\)\.astype\(str\)", feat_code)
            )
            if not has_guard:
                return False, (
                    "Static checks: `.str` usage requires a dtype guard. "
                    "Use the SAFE STRING TEMPLATE from the system prompt."
                )

        if hits:
            return False, "Static checks failed:\n- " + "\n- ".join(hits)

        return True, "OK"
