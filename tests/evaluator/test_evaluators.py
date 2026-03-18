"""
T-EV-01~13 — Evaluator tests.
"""
from __future__ import annotations

import math

import pandas as pd
import pytest

from cadenza.common.constants import TRACK_ID_COL
from cadenza.evaluator.evaluators import (
    EmptyGroundTruthPenaltyEvaluator,
    GenerationAccuracyEvaluator,
    GenerationTokenF1Evaluator,
    RetrievalF1Evaluator,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _df(ids: list, **cols) -> pd.DataFrame:
    return pd.DataFrame({TRACK_ID_COL: ids, **cols})


# ── T-EV-01 ───────────────────────────────────────────────────────────────────

def test_ev_01_retrieval_f1_perfect_match():
    pred = _df([0, 1, 2])
    gt   = _df([0, 1, 2])
    assert RetrievalF1Evaluator()(pred, gt) == pytest.approx(1.0)


# ── T-EV-02 ───────────────────────────────────────────────────────────────────

def test_ev_02_retrieval_f1_partial_match():
    # pred={0,1,2}, gt={1,2,3}
    # intersection={1,2}, precision=2/3, recall=2/3 → F1=2/3
    pred = _df([0, 1, 2])
    gt   = _df([1, 2, 3])
    result = RetrievalF1Evaluator()(pred, gt)
    assert result == pytest.approx(2 / 3)


def test_ev_02_retrieval_f1_no_overlap():
    pred = _df([0, 1])
    gt   = _df([2, 3])
    assert RetrievalF1Evaluator()(pred, gt) == pytest.approx(0.0)


def test_ev_02_retrieval_f1_subset_pred():
    # pred={0}, gt={0,1,2} → precision=1.0, recall=1/3 → F1=0.5
    pred = _df([0])
    gt   = _df([0, 1, 2])
    assert RetrievalF1Evaluator()(pred, gt) == pytest.approx(0.5)


# ── T-EV-03 ───────────────────────────────────────────────────────────────────

def test_ev_03_retrieval_f1_empty_gt_empty_pred():
    pred = _df([])
    gt   = _df([])
    assert RetrievalF1Evaluator()(pred, gt) == pytest.approx(1.0)


# ── T-EV-04 ───────────────────────────────────────────────────────────────────

def test_ev_04_retrieval_f1_empty_gt_nonempty_pred():
    pred = _df([0, 1])
    gt   = _df([])
    assert RetrievalF1Evaluator()(pred, gt) == pytest.approx(0.0)


def test_ev_04_retrieval_f1_nonempty_gt_empty_pred():
    pred = _df([])
    gt   = _df([0, 1])
    assert RetrievalF1Evaluator()(pred, gt) == pytest.approx(0.0)


# ── T-EV-05 ───────────────────────────────────────────────────────────────────

def test_ev_05_empty_gt_penalty_no_fp():
    ev = EmptyGroundTruthPenaltyEvaluator(base=0.5, tau=5.0)
    pred = _df([])
    gt   = _df([])
    # fp=0 → base * exp(0) = base
    assert ev(pred, gt) == pytest.approx(0.5)


def test_ev_05_empty_gt_penalty_no_track_col():
    ev = EmptyGroundTruthPenaltyEvaluator(base=0.5, tau=5.0)
    # prediction without TRACK_ID_COL → treated as fp=0
    pred = pd.DataFrame({"text": ["hello"]})
    gt   = _df([])
    assert ev(pred, gt) == pytest.approx(0.5)


def test_ev_05_empty_gt_penalty_none_prediction():
    ev = EmptyGroundTruthPenaltyEvaluator(base=0.5, tau=5.0)
    assert ev(None, _df([])) == pytest.approx(0.5)


# ── T-EV-06 ───────────────────────────────────────────────────────────────────

def test_ev_06_empty_gt_penalty_monotone_decreasing():
    ev = EmptyGroundTruthPenaltyEvaluator(base=1.0, tau=2.0)
    gt = _df([])
    scores = [ev(_df(list(range(fp))), gt) for fp in range(6)]
    # Each score must be strictly less than the previous
    for i in range(1, len(scores)):
        assert scores[i] < scores[i - 1], f"Not monotone at fp={i}"


def test_ev_06_empty_gt_penalty_formula():
    base, tau = 0.8, 3.0
    ev = EmptyGroundTruthPenaltyEvaluator(base=base, tau=tau)
    fp = 4
    pred = _df(list(range(fp)))
    gt   = _df([])
    expected = base * math.exp(-fp / tau)
    assert ev(pred, gt) == pytest.approx(expected)


# ── T-EV-07 ───────────────────────────────────────────────────────────────────

def test_ev_07_generation_accuracy_exact_match():
    pred = _df([0, 1], answer=["Paris", "Berlin"])
    gt   = _df([0, 1], answer=["paris", "BERLIN"])   # case-insensitive
    ev = GenerationAccuracyEvaluator(target_col="answer")
    assert ev(pred, gt) == pytest.approx(1.0)


def test_ev_07_generation_accuracy_partial():
    pred = _df([0, 1, 2], answer=["Paris", "London", "Rome"])
    gt   = _df([0, 1, 2], answer=["Paris", "Berlin", "Rome"])
    ev = GenerationAccuracyEvaluator(target_col="answer")
    assert ev(pred, gt) == pytest.approx(2 / 3)


def test_ev_07_generation_accuracy_different_gt_col():
    # When target_col == gt_col, suffixes _pred/_gt are applied correctly.
    # When they differ, columns keep their original names (no suffix needed).
    # Test the common case: same column name, explicit ground_truth_col kwarg.
    pred = _df([0], answer=["Paris"])
    gt   = _df([0], answer=["paris"])
    ev = GenerationAccuracyEvaluator(target_col="answer", ground_truth_col="answer")
    assert ev(pred, gt) == pytest.approx(1.0)


# ── T-EV-08 ───────────────────────────────────────────────────────────────────

def test_ev_08_generation_accuracy_empty_merge():
    # No common IDs → inner join is empty
    pred = _df([0, 1], answer=["a", "b"])
    gt   = _df([2, 3], answer=["c", "d"])
    ev = GenerationAccuracyEvaluator(target_col="answer")
    assert ev(pred, gt) == pytest.approx(0.0)


# ── T-EV-09 ───────────────────────────────────────────────────────────────────

def test_ev_09_token_f1_perfect_match():
    pred = _df([0], text=["the quick brown fox"])
    gt   = _df([0], text=["the quick brown fox"])
    ev = GenerationTokenF1Evaluator(target_col="text")
    assert ev(pred, gt) == pytest.approx(1.0)


def test_ev_09_token_f1_case_insensitive():
    pred = _df([0], text=["The Quick Brown Fox"])
    gt   = _df([0], text=["the quick brown fox"])
    ev = GenerationTokenF1Evaluator(target_col="text")
    assert ev(pred, gt) == pytest.approx(1.0)


# ── T-EV-10 ───────────────────────────────────────────────────────────────────

def test_ev_10_token_f1_partial_overlap():
    # pred={"good", "movie"}, gt={"a", "good", "movie"}
    # common={"good","movie"}, prec=1.0, rec=2/3 → F1=0.8
    pred = _df([0], text=["good movie"])
    gt   = _df([0], text=["a good movie"])
    ev = GenerationTokenF1Evaluator(target_col="text")
    result = ev(pred, gt)
    assert 0.0 < result < 1.0
    assert result == pytest.approx(2 * 1.0 * (2 / 3) / (1.0 + 2 / 3))


def test_ev_10_token_f1_averaged_over_rows():
    pred = _df([0, 1], text=["hello world", "foo bar"])
    gt   = _df([0, 1], text=["hello world", "baz qux"])
    ev = GenerationTokenF1Evaluator(target_col="text")
    # row 0: F1=1.0, row 1: F1=0.0 → mean=0.5
    assert ev(pred, gt) == pytest.approx(0.5)


# ── T-EV-11 ───────────────────────────────────────────────────────────────────

def test_ev_11_token_f1_no_overlap():
    pred = _df([0], text=["hello world"])
    gt   = _df([0], text=["foo bar baz"])
    ev = GenerationTokenF1Evaluator(target_col="text")
    assert ev(pred, gt) == pytest.approx(0.0)


def test_ev_11_token_f1_empty_prediction():
    """Empty prediction returns 0.0."""
    pred = pd.DataFrame({"text": pd.Series([], dtype=str), TRACK_ID_COL: pd.Series([], dtype=int)})
    gt   = _df([0], text=["hello"])
    ev = GenerationTokenF1Evaluator(target_col="text")
    assert ev(pred, gt) == pytest.approx(0.0)


# ── T-EV-12 ───────────────────────────────────────────────────────────────────

def test_ev_12_retrieval_f1_missing_track_id_raises_keyerror():
    """RetrievalF1 requires TRACK_ID_COL; missing → KeyError (expected behaviour)."""
    pred = pd.DataFrame({"text": ["a", "b"]})
    gt   = _df([0, 1])
    with pytest.raises(KeyError):
        RetrievalF1Evaluator()(pred, gt)


def test_ev_12_generation_accuracy_positional_match():
    """Positional comparison works regardless of TRACK_ID presence."""
    pred = pd.DataFrame({"answer": ["Paris"]})
    gt   = _df([0], answer=["Paris"])
    ev = GenerationAccuracyEvaluator(target_col="answer")
    assert ev(pred, gt) == 1.0


# ── T-EV-13 ───────────────────────────────────────────────────────────────────

def test_ev_13_all_evaluators_are_callable():
    """All evaluators satisfy Callable[[DataFrame, DataFrame], float]."""
    evaluators = [
        RetrievalF1Evaluator(),
        EmptyGroundTruthPenaltyEvaluator(),
        GenerationAccuracyEvaluator(target_col="text"),
        GenerationTokenF1Evaluator(target_col="text"),
    ]
    pred = _df([0], text=["hello"])
    gt   = _df([0], text=["hello"])

    for ev in evaluators:
        result = ev(pred, gt)
        assert isinstance(result, float), f"{type(ev).__name__} must return float"
        assert 0.0 <= result <= 1.0, f"{type(ev).__name__} result out of [0,1]"


def test_ev_13_evaluators_usable_as_quality_evaluator_config():
    """Evaluators can be assigned to PhysicalConfig.quality_evaluator and called."""
    from cadenza.planner.physical.config import PhysicalConfig

    ev = RetrievalF1Evaluator()
    config = PhysicalConfig(quality_evaluator=ev)

    pred = _df([0, 1])
    gt   = _df([0, 1])
    result = config.quality_evaluator(pred, gt)
    assert result == pytest.approx(1.0)
