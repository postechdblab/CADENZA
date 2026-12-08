# Extracted from SemBench-CADENZA; see benchmarks/sembench/SOURCE.md.
"""Seed-example helpers for MMQA cadenza join operators.

Mirrors ecomm operator_seeds.py but pulls positives from the per-query
``ground_truth`` JSON (in ``files/mmqa/query/natural_language/``)
rather than DuckDB SQL — MMQA gold is small and inline.

Used by cadenza Q2a/Q2b (table×image join on racetrack logos) and
Q7 (airline×image join). Without seeds, BO sample=50 from a 90,000
cartesian product almost never sees a true positive, so the BO-tuned
SigLIP threshold ends up too loose and the filter degenerates.
"""
from __future__ import annotations

import json
import os
import random
from typing import Any, Tuple

import pandas as pd


from pathlib import Path
_NL_DIR = Path(__file__).resolve().parents[1] / "specs" / "mmqa"


def _load_gt_pairs(query_id: str) -> list[tuple[Any, str]]:
    """Return the (left_id, right_filename) gold pairs for a join query.

    Q2a / Q2b: ground_truth = [[ID, image_filename], ...] (Q2b adds a
    third color element — discarded for join seeding).
    Q7:       ground_truth = [[Airlines, image_filename], ...].
    """
    p = os.path.join(_NL_DIR, f"q{query_id}.json")
    with open(p) as f:
        spec = json.load(f)
    raw = spec.get("ground_truth") or []
    pairs: list[tuple[Any, str]] = []
    for entry in raw:
        if not isinstance(entry, (list, tuple)) or len(entry) < 2:
            continue
        pairs.append((entry[0], entry[1]))
    return pairs


def load_join_seeds(
    query_id: str,
    *,
    left_df: pd.DataFrame,
    right_df: pd.DataFrame,
    left_id_col: str,
    right_id_col: str,
    left_holds_table: bool,
    n_pos: int = 5,
    n_neg: int = 5,
    random_state: int = 42,
    hard_negatives: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build a (left_seed_df, right_seed_df) pair for sem_join's
    ``seed_examples=`` argument.

    GT pairs are stored as (table_id, image_filename). Set
    ``left_holds_table=True`` if the join's left side is the table df
    (Q7 pattern: tampa_airport ⋈ images), and False if the left side
    is the image df (Q2a/Q2b pattern: images ⋈ ap_warrior).
    """
    pairs = _load_gt_pairs(query_id)
    rng = random.Random(random_state)

    def _filename(p: str) -> str:
        return os.path.basename(str(p))

    left_id_str = left_df[left_id_col].astype(str)
    right_id_str = right_df[right_id_col].apply(_filename) if not left_holds_table else right_df[right_id_col].astype(str)
    if left_holds_table:
        # left holds table id, right holds image filepath
        right_id_str = right_df[right_id_col].apply(_filename)
        left_lookup = {(str(t), fn): (str(t), fn) for (t, fn) in pairs}
    else:
        # left holds image filepath, right holds table id
        left_id_str = left_df[left_id_col].apply(_filename)
        right_id_str = right_df[right_id_col].astype(str)

    # Re-orient gold pairs to (left_key, right_key) for lookup
    if left_holds_table:
        gold_pairs = [(str(t), fn) for (t, fn) in pairs]
    else:
        gold_pairs = [(fn, str(t)) for (t, fn) in pairs]

    left_set = set(left_id_str)
    right_set = set(right_id_str)
    viable_pos = [(l, r) for (l, r) in gold_pairs if l in left_set and r in right_set]
    pos_pair_strs = rng.sample(viable_pos, min(n_pos, len(viable_pos)))

    gold_set = set(gold_pairs)
    left_ids = left_id_str.tolist()
    right_ids = right_id_str.tolist()
    neg_pair_strs: list[tuple[str, str]] = []

    if hard_negatives:
        # Hard negatives: pairs that share one gold component but pair it
        # with a *different* gold's other component (or a non-gold sibling
        # of the same class). For an airline-logo join, this means
        # ``(gold_airline_A, gold_image_of_B)`` — a real airline name
        # matched against another real airline's logo. SigLIP rates these
        # moderately high (both look "aviation-y"), forcing BO out of the
        # wide Q=1.0 plateau that random negatives produce, and pushing
        # the threshold strict.
        gold_left_set = {l for (l, _) in gold_pairs}
        gold_right_set = {r for (_, r) in gold_pairs}
        # Cross-pairs of gold lefts × gold rights, excluding actual gold pairs.
        cross_pairs = [
            (l, r)
            for l in gold_left_set
            for r in gold_right_set
            if (l, r) not in gold_set and l in left_set and r in right_set
        ]
        # Also include non-gold lefts × gold rights (different airline,
        # real airline logo) — same idea, larger pool.
        nongold_left = [l for l in left_id_str.unique() if l not in gold_left_set]
        nongold_right = [r for r in right_id_str.unique() if r not in gold_right_set]
        outer_pairs = [
            (l, r) for l in nongold_left for r in gold_right_set
        ] + [
            (l, r) for l in gold_left_set for r in nongold_right
        ]
        rng.shuffle(cross_pairs)
        rng.shuffle(outer_pairs)
        # Prefer cross_pairs (strongest hard negatives) then fill with
        # outer_pairs.
        for pair in cross_pairs + outer_pairs:
            if len(neg_pair_strs) >= n_neg:
                break
            if pair in gold_set:
                continue
            neg_pair_strs.append(pair)

    attempts = 0
    while (
        len(neg_pair_strs) < n_neg
        and attempts < n_neg * 50
        and left_ids and right_ids
    ):
        l = rng.choice(left_ids)
        r = rng.choice(right_ids)
        attempts += 1
        if (l, r) in gold_set:
            continue
        neg_pair_strs.append((l, r))

    all_pairs = pos_pair_strs + neg_pair_strs

    left_indices: list[Any] = []
    right_indices: list[Any] = []
    for (l, r) in all_pairs:
        l_hits = left_df.index[left_id_str == l].tolist()
        r_hits = right_df.index[right_id_str == r].tolist()
        if not l_hits or not r_hits:
            continue
        left_indices.append(l_hits[0])
        right_indices.append(r_hits[0])

    return left_df.loc[left_indices].copy(), right_df.loc[right_indices].copy()
