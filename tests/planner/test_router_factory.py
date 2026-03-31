"""
T-RF-* — RouterFactory tests.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from cadenza.planner.physical.router.router_factory import RouterFactory


# ── Helpers ───────────────────────────────────────────────────────────────────

def _small_df(n: int = 5) -> pd.DataFrame:
    return pd.DataFrame({"text": [f"row {i}" for i in range(n)]})


def _good_response() -> str:
    """Minimal valid 4-block LLM response."""
    return """\
```text
ROUTER_NAME=TestRouter
```
```python
# FEATURE_EXTRACTOR_CODE
def extract_features(df):
    import numpy as np
    n = len(df)
    return {"f1": np.linspace(0.1, 0.9, n)}
```
```python
# SCORING_FN_CODE
def score(features):
    import numpy as np
    return features["f1"]
```
```python
# MOCK_DATA_CODE
import pandas as pd
import numpy as np
df = pd.DataFrame({"text": ["hello", "world", "test"]})
```
"""


def _make_lm(response: str) -> MagicMock:
    lm = MagicMock()
    lm.complete.return_value = response
    return lm


# ── T-RF-01 ───────────────────────────────────────────────────────────────────

def test_rf_01_create_random_returns_callable():
    fn = RouterFactory.create_random("TestOp")
    assert callable(fn)


def test_rf_01_create_random_length_matches_df():
    fn = RouterFactory.create_random()
    for n in [1, 5, 10, 0]:
        df = _small_df(n)
        result = fn(df)
        assert len(result) == n


def test_rf_01_create_random_values_in_0_1():
    fn = RouterFactory.create_random()
    df = _small_df(100)
    result = fn(df)
    assert np.all(result >= 0.0)
    assert np.all(result <= 1.0)


# ── T-RF-02 ───────────────────────────────────────────────────────────────────

def test_rf_02_create_generative_success_first_try():
    lm = _make_lm(_good_response())
    fn = RouterFactory.create_generative(
        lm=lm,
        data_contract="Operator: TestOp\nModality: text",
        stage_names=["specialized", "general_purpose"],
    )
    assert callable(fn)
    df = _small_df(4)
    result = fn(df)
    assert len(result) == 4
    # LLM was called exactly once (first attempt succeeded)
    assert lm.complete.call_count == 1


# ── T-RF-03 ───────────────────────────────────────────────────────────────────

def test_rf_03_create_generative_retries_on_verify_failure():
    """First LLM response fails verification; second succeeds."""
    bad_response = """\
```text
ROUTER_NAME=BadRouter
```
```python
# FEATURE_EXTRACTOR_CODE
def extract_features(df):
    return {"f1": [0.5]}  # wrong length — will fail verify
```
```python
# SCORING_FN_CODE
def score(features):
    return features["f1"]
```
```python
# MOCK_DATA_CODE
import pandas as pd
df = pd.DataFrame({"text": ["a", "b", "c"]})
```
"""
    lm = MagicMock()
    lm.complete.side_effect = [bad_response, _good_response()]

    fn = RouterFactory.create_generative(
        lm=lm,
        data_contract="Operator: TestOp",
        stage_names=["specialized", "general_purpose"],
        max_outer_retries=3,
        max_parse_retries=1,
    )
    assert callable(fn)
    # LLM must have been called at least twice (bad → good)
    assert lm.complete.call_count >= 2


# ── T-RF-04 ───────────────────────────────────────────────────────────────────

def test_rf_04_max_retries_exceeded_fallback_to_random():
    """If all synthesis attempts fail, falls back to create_random."""
    broken_response = "no fenced blocks here at all"
    lm = _make_lm(broken_response)

    fn = RouterFactory.create_generative(
        lm=lm,
        data_contract="Operator: TestOp",
        stage_names=["specialized", "general_purpose"],
        max_outer_retries=2,
        max_parse_retries=1,
    )
    assert callable(fn)
    # Must still work as a router (random fallback)
    df = _small_df(5)
    result = fn(df)
    assert len(result) == 5


# ── T-RF-05 ───────────────────────────────────────────────────────────────────

def test_rf_05_verify_router_code_length_mismatch_fails():
    feat_code = """\
def extract_features(df):
    return {"f1": [0.5, 0.5]}  # always length 2, regardless of df length
"""
    score_code = """\
def score(features):
    return features["f1"]
"""
    mock_code = """\
import pandas as pd
df = pd.DataFrame({"text": ["a", "b", "c", "d"]})  # length 4 != 2
"""
    ok, report = RouterFactory._verify_router_code(feat_code, score_code, mock_code)
    assert not ok
    assert "length" in report.lower() or "len" in report.lower()


# ── T-RF-06 ───────────────────────────────────────────────────────────────────

def test_rf_06_verify_router_code_nan_in_scores_fails():
    feat_code = """\
def extract_features(df):
    import numpy as np
    return {"f1": np.full(len(df), float("nan"))}
"""
    score_code = """\
def score(features):
    return features["f1"]
"""
    mock_code = """\
import pandas as pd
df = pd.DataFrame({"text": ["a", "b", "c"]})
"""
    ok, report = RouterFactory._verify_router_code(feat_code, score_code, mock_code)
    assert not ok
    assert "nan" in report.lower()


# ── T-RF-07 ───────────────────────────────────────────────────────────────────

def test_rf_07_static_safety_checks_str_usage_fails():
    feat_code_with_str = """\
def extract_features(df):
    lengths = df["text"].str.len()
    return {"len": lengths}
"""
    score_code = """\
def score(features):
    return features["len"] / (features["len"] + 10.0)
"""
    mock_code = """\
import pandas as pd
df = pd.DataFrame({"text": ["hello", "world"]})
"""
    ok, report = RouterFactory._static_safety_checks(feat_code_with_str, score_code, mock_code)
    assert not ok
    assert ".str" in report or "str" in report.lower()


def test_rf_07_static_safety_checks_passes_clean_code():
    feat_code = """\
def extract_features(df):
    import numpy as np
    return {"f1": np.full(len(df), 0.3)}
"""
    score_code = """\
def score(features):
    return features["f1"]
"""
    mock_code = """\
import pandas as pd
df = pd.DataFrame({"x": [1, 2]})
"""
    ok, report = RouterFactory._static_safety_checks(feat_code, score_code, mock_code)
    assert ok, report


def test_rf_07_static_safety_checks_iterrows_fails():
    feat_code = """\
def extract_features(df):
    vals = [row["x"] for _, row in df.iterrows()]
    return {"f1": vals}
"""
    score_code = """\
def score(features):
    return features["f1"]
"""
    mock_code = """\
import pandas as pd
df = pd.DataFrame({"x": [1.0, 2.0]})
"""
    ok, report = RouterFactory._static_safety_checks(feat_code, score_code, mock_code)
    assert not ok
    assert "iterrows" in report.lower()


# ── T-RF-08: Score variance (routing collapse) ──────────────────────────────

def test_rf_08_verify_constant_scores_fails():
    """Constant scores (std ≈ 0) should fail verification."""
    feat_code = """\
def extract_features(df):
    import numpy as np
    return {"f1": np.full(len(df), 0.5)}
"""
    score_code = """\
def score(features):
    return features["f1"]
"""
    mock_code = """\
import pandas as pd
df = pd.DataFrame({"text": ["a", "b", "c"]})
"""
    ok, report = RouterFactory._verify_router_code(feat_code, score_code, mock_code)
    assert not ok
    assert "variance" in report.lower() or "std" in report.lower()


def test_rf_08_verify_varied_scores_passes():
    """Scores with enough spread should pass verification."""
    feat_code = """\
def extract_features(df):
    import numpy as np
    return {"f1": np.linspace(0.1, 0.9, len(df))}
"""
    score_code = """\
def score(features):
    return features["f1"]
"""
    mock_code = """\
import pandas as pd
df = pd.DataFrame({"text": ["a", "b", "c"]})
"""
    ok, report = RouterFactory._verify_router_code(feat_code, score_code, mock_code)
    assert ok, report


def test_rf_08_verify_small_mock_skips_variance_check():
    """Mock data with 1-2 rows should skip variance check (even if constant)."""
    feat_code = """\
def extract_features(df):
    import numpy as np
    return {"f1": np.full(len(df), 0.5)}
"""
    score_code = """\
def score(features):
    return features["f1"]
"""
    mock_code = """\
import pandas as pd
df = pd.DataFrame({"text": ["a", "b"]})
"""
    ok, report = RouterFactory._verify_router_code(feat_code, score_code, mock_code)
    assert ok, report


# ── T-RF-09: Binary operator router ──────────────────────────────────────────

def _binary_good_response() -> str:
    """Valid LLM response for a binary (pair) operator using relationship features."""
    return """\
```text
ROUTER_NAME=NLIPairRouter
```
```python
# FEATURE_EXTRACTOR_CODE
def extract_features(df):
    import numpy as np
    left = df["left"].fillna("").astype(str)
    right = df["right"].fillna("").astype(str)
    left_len = np.log1p(left.str.len())
    right_len = np.log1p(right.str.len())
    ratio = np.minimum(left_len, right_len) / np.maximum(left_len, right_len).clip(lower=1)
    return {"left_len": left_len, "right_len": right_len, "ratio": ratio}
```
```python
# SCORING_FN_CODE
def score(features):
    return features["ratio"] * 0.5 + features["left_len"] / (features["left_len"] + 5) * 0.5
```
```python
# MOCK_DATA_CODE
import pandas as pd
import numpy as np
df = pd.DataFrame({"left": ["hello world", "short", "a very long sentence here"],
                    "right": ["hello world", "completely different text", "a"]})
```
"""


def _binary_df() -> pd.DataFrame:
    return pd.DataFrame({
        "left":  ["same text", "hello", "a" * 200, "x", "short phrase"],
        "right": ["same text", "completely different topic here", "b", "y" * 150, "short phrase too"],
    })


def test_rf_09_binary_router_callable_and_correct_length():
    """Binary router produced from mock LLM works on a left/right DataFrame."""
    lm = _make_lm(_binary_good_response())
    fn = RouterFactory.create_generative(
        lm=lm,
        data_contract=(
            "Operator: OpTextNLI\nModality: text\nType: MAP\n"
            "Description: Natural language inference over a text pair.\n"
            "Bindings (input slot → dtype):\n  left: string\n  right: string\n"
            "Input type: PAIR — features should capture the RELATIONSHIP between left and right.\n"
            "Outputs:\n  label: string"
        ),
        stage_names=["nli_deberta", "llm_classification"],
    )
    df = _binary_df()
    result = fn(df)
    assert len(result) == len(df)
    assert all(np.isfinite(result))
    assert all(0 <= v <= 1 for v in result)


def test_rf_09_binary_router_scores_in_0_1():
    """Binary router scores are bounded in [0, 1]."""
    lm = _make_lm(_binary_good_response())
    fn = RouterFactory.create_generative(
        lm=lm,
        data_contract="Operator: OpTextNLI\nBindings:\n  left: string\n  right: string",
        stage_names=["stage0", "stage1"],
    )
    result = fn(_binary_df())
    assert np.all(result >= 0.0)
    assert np.all(result <= 1.0)


def test_rf_09_binary_verify_pair_mock_passes():
    """Verification passes for well-formed binary feature extractor + scorer."""
    feat_code = """\
def extract_features(df):
    import numpy as np
    left = df["left"].fillna("").astype(str)
    right = df["right"].fillna("").astype(str)
    left_len = np.log1p(left.str.len())
    right_len = np.log1p(right.str.len())
    ratio = np.minimum(left_len, right_len) / np.maximum(left_len, right_len).clip(lower=1)
    return {"left_len": left_len, "right_len": right_len, "ratio": ratio}
"""
    score_code = """\
def score(features):
    return features["ratio"] * 0.5 + features["left_len"] / (features["left_len"] + 5) * 0.5
"""
    mock_code = """\
import pandas as pd
df = pd.DataFrame({"left": ["hello world", "short", "a very long sentence here"],
                    "right": ["hello world", "completely different text", "a"]})
"""
    ok, report = RouterFactory._verify_router_code(feat_code, score_code, mock_code)
    assert ok, report
