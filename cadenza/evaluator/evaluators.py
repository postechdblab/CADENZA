"""
evaluator/evaluators.py
─────────────────────────────────────
Quality evaluators for use with PhysicalPlanOptimizer.

Each evaluator implements:
    __call__(prediction: pd.DataFrame, ground_truth: pd.DataFrame) -> float

and can be passed directly as PhysicalConfig.quality_evaluator.

Row matching between prediction and ground_truth is done via TRACK_ID_COL
("_cadenza_track_id"), which the execution engine automatically injects
into SCAN results.

Ported from lotus/cadenza/evaluator/evaluators.py.
Changes: import path only (lotus.cadenza → cadenza).
"""
import math
from typing import Optional

import pandas as pd

from cadenza.common.constants import TRACK_ID_COL


class RetrievalF1Evaluator:
    """Evaluates FILTER / retrieval tasks via set-overlap F1 on row IDs.

    Computes F1 = harmonic mean of precision and recall where:
      - precision = |pred ∩ gt| / |pred|
      - recall    = |pred ∩ gt| / |gt|

    Edge cases:
      - empty GT + empty pred → 1.0  (nothing to retrieve, nothing returned)
      - empty GT + non-empty pred → 0.0  (false positives with no ground truth)
      - non-empty GT + empty pred → 0.0  (missed all positives)
    """

    def __call__(self, prediction: pd.DataFrame, ground_truth: pd.DataFrame) -> float:
        pred_ids = set(prediction[TRACK_ID_COL].dropna())
        gt_ids = set(ground_truth[TRACK_ID_COL].dropna())

        if not gt_ids:
            return 1.0 if not pred_ids else 0.0

        if not pred_ids:
            return 0.0

        intersection = pred_ids.intersection(gt_ids)

        precision = len(intersection) / len(pred_ids)
        recall = len(intersection) / len(gt_ids)

        if precision + recall == 0:
            return 0.0

        return 2 * (precision * recall) / (precision + recall)


class EmptyGroundTruthPenaltyEvaluator:
    """Penalises false positives when the ground truth is all-negative.

    Used when ground_truth is empty (no positive examples exist).
    Returns base * exp(-fp / tau), where fp = number of unique predicted IDs.

    Args:
        base: Score when prediction is empty (fp=0). Default 0.5.
        tau:  Decay constant. Larger tau = slower penalty growth. Default 5.0.
    """

    def __init__(self, base: float = 0.5, tau: float = 5.0) -> None:
        self.base = float(base)
        self.tau = float(tau)

    def __call__(self, prediction: pd.DataFrame, ground_truth: pd.DataFrame) -> float:
        if prediction is None or prediction.empty or TRACK_ID_COL not in prediction.columns:
            fp = 0
        else:
            fp = int(prediction[TRACK_ID_COL].dropna().nunique())
        return float(self.base * math.exp(-fp / max(self.tau, 1e-9)))


class GenerationAccuracyEvaluator:
    """Evaluates MAP / generation tasks via case-insensitive exact-match accuracy.

    Joins prediction and ground_truth on TRACK_ID_COL, then computes
    the fraction of rows where normalize(pred) == normalize(gt).

    Args:
        target_col:       Column in prediction DataFrame to evaluate.
        ground_truth_col: Column in ground_truth DataFrame to compare against.
                          Defaults to target_col if not specified.
    """

    def __init__(self, target_col: str, ground_truth_col: Optional[str] = None) -> None:
        self.target_col = target_col
        self.gt_col = ground_truth_col if ground_truth_col else target_col

    def __call__(self, prediction: pd.DataFrame, ground_truth: pd.DataFrame) -> float:
        try:
            pred_slice = prediction[[TRACK_ID_COL, self.target_col]].rename(
                columns={self.target_col: "_pred_val"}
            )
            gt_slice = ground_truth[[TRACK_ID_COL, self.gt_col]].rename(
                columns={self.gt_col: "_gt_val"}
            )
            merged = pd.merge(pred_slice, gt_slice, on=TRACK_ID_COL, how="inner")
        except KeyError:
            return 0.0

        if merged.empty:
            return 0.0

        def normalize(text: str) -> str:
            return str(text).strip().lower()

        matches = merged.apply(
            lambda row: normalize(row["_pred_val"]) == normalize(row["_gt_val"]),
            axis=1,
        )
        return float(matches.mean())


class GenerationTokenF1Evaluator:
    """Evaluates MAP / generation tasks via token-overlap F1.

    Better than exact-match when partial credit is appropriate:
    e.g. "Apple." vs "apple" or "Good movie" vs "A good movie".

    Computes per-row token F1 then averages.

    Args:
        target_col:       Column in prediction DataFrame to evaluate.
        ground_truth_col: Column in ground_truth DataFrame to compare against.
                          Defaults to target_col if not specified.
    """

    def __init__(self, target_col: str, ground_truth_col: Optional[str] = None) -> None:
        self.target_col = target_col
        self.gt_col = ground_truth_col if ground_truth_col else target_col

    def _compute_f1(self, pred_text: str, gt_text: str) -> float:
        pred_tokens = set(str(pred_text).lower().strip().split())
        gt_tokens = set(str(gt_text).lower().strip().split())

        if not pred_tokens or not gt_tokens:
            return 1.0 if pred_tokens == gt_tokens else 0.0

        common = pred_tokens & gt_tokens
        if not common:
            return 0.0

        prec = len(common) / len(pred_tokens)
        rec = len(common) / len(gt_tokens)
        return 2 * (prec * rec) / (prec + rec)

    def _resolve_target_col(self, df: pd.DataFrame) -> str:
        """Find the target column in the DataFrame.

        If self.target_col exists, use it.  Otherwise fall back to the first
        column that is NOT TRACK_ID_COL and not a common input column (id, text, etc.).
        This handles the case where a CATALOG operator produces output columns
        with operator-specific names (e.g. 'label') instead of the generic
        'map_output' name the orchestrator expects.
        """
        if self.target_col in df.columns:
            return self.target_col
        # Find new columns (not track id, not common input names)
        skip = {TRACK_ID_COL, "id", "text", "input", "description"}
        candidates = [c for c in df.columns if c not in skip]
        if candidates:
            return candidates[-1]  # last new column is typically the operator output
        return self.target_col  # will raise KeyError downstream

    def __call__(self, prediction: pd.DataFrame, ground_truth: pd.DataFrame) -> float:
        pred_target = self._resolve_target_col(prediction)

        try:
            # Rename to fixed names before merge to avoid suffix issues
            # when pred_target != gt_col (suffixes only apply on name clash)
            pred_slice = prediction[[TRACK_ID_COL, pred_target]].rename(
                columns={pred_target: "_pred_val"}
            )
            gt_slice = ground_truth[[TRACK_ID_COL, self.gt_col]].rename(
                columns={self.gt_col: "_gt_val"}
            )
            merged = pd.merge(pred_slice, gt_slice, on=TRACK_ID_COL, how="inner")
        except KeyError:
            return 0.0

        if merged.empty:
            return 0.0

        f1_scores = merged.apply(
            lambda row: self._compute_f1(row["_pred_val"], row["_gt_val"]),
            axis=1,
        )
        return float(f1_scores.mean())
