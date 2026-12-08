# Extracted from SemBench-CADENZA; see benchmarks/sembench/SOURCE.md.
"""Per-operator GT specifications and precomputable seed loaders.

Cadenza's ``sem_filter`` / ``sem_join`` accept a ``seed_examples`` kwarg
that injects externally-chosen rows into the oracle validation sample.
With ``oracle_skip_enabled=True`` (the default), seeded rows are
oracle-labelled once; they are then excluded from the plan pipeline, and
oracle-positive rows are merged directly into the final output. So
hinting is free of plan/proxy compute, but it is not neutral at the
benchmark-semantics layer — oracle-positive seeds short-circuit into
results. Use only when the oracle's NL judgement agrees with the
benchmark's gold label (see q8/q9/q10 where oracle_skip=False is set
per-call for the opposite case).

This module centralises the "what's the GT for each operator?" question.
Every sem_filter / sem_join across the ecomm benchmark is registered in
:data:`SPECS` with a DuckDB SQL that computes its operator-local positive
set. Results are cached to disk (``.seed_cache/``) keyed by
``(query_id, sf, op_id)`` so the DuckDB cost is paid once per scale
factor.

Dialect files call :func:`load_filter_seeds` / :func:`load_join_seeds` /
:func:`load_cascaded_join_seeds` — each returns the seed list ready to
hand to ``sem_filter`` / ``sem_join``. The CLI in
``precompute_seeds.py`` iterates over :data:`SPECS` and prefills the
cache ahead of a run so that even the first query execution pays zero
DuckDB cost.
"""

from __future__ import annotations

import json
import os
import random
from typing import Any

import pandas as pd

from .common import (
    _cached_gt_ids,
    _load_gt_ids,
    _seed_cache_path,
)


# ── SPECS ───────────────────────────────────────────────────────────────
#
# Keyed by (query_id, op_id). op_id is a stable identifier used as the
# cache tag and the lookup handle from dialect code.
#
# "kind" values:
#   "filter"        — SQL returns single ``id`` column
#   "join"          — SQL returns single ``id`` column formatted as
#                     "{left_id}-{right_id}" (matches ecomm main-GT join
#                     format so ``_cached_gt_ids`` can consume it)
#   "main_gt"       — reuse the query's top-level ``ground_truth`` SQL
#                     for a filter (main GT returns single ``id`` col).
#   "join_cascaded" — operator input is itself a merged df (post-join);
#                     positives come from the main-GT tuple string (e.g.
#                     "a-b-c") split into positions, then resolved
#                     against materialized prior-op outputs via
#                     ``left_parts`` / ``right_parts`` index slices and
#                     ``left_match_cols`` / ``right_match_cols`` column
#                     names.
SPECS: dict[tuple[int, str], dict[str, Any]] = {
    # ── q1: single filter (Reebok Backpacks) ─────────────────────────
    (1, "filter"): {"kind": "main_gt", "id_col": "id"},

    # ── q2: single filter (Sports Shoes + Yellow+Silver) ─────────────
    (2, "filter"): {"kind": "main_gt", "id_col": "id"},

    # ── q7: single join (same articleType + brand, price<=500) ───────
    (7, "join"): {"kind": "main_gt"},

    # ── q8: self-join (description length >= 3000) ───────────────────
    (8, "join"): {"kind": "main_gt"},

    # ── q9: self-join (same category + color, excluded colour1/2) ────
    (9, "join"): {"kind": "main_gt"},

    # ── q10: 3 filters (category+price<=1000) + 2 joins ──────────────
    (10, "filter_footwear"): {
        "kind": "filter",
        "id_col": "id",
        "sql": """
            SELECT id FROM read_parquet('styles_details.parquet')
            WHERE masterCategory.typeName = 'Footwear' AND price <= 1000
        """,
    },
    (10, "filter_bottomwear"): {
        "kind": "filter",
        "id_col": "id",
        "sql": """
            SELECT id FROM read_parquet('styles_details.parquet')
            WHERE masterCategory.typeName = 'Apparel'
              AND subCategory.typeName = 'Bottomwear'
              AND price <= 1000
        """,
    },
    (10, "filter_topwear"): {
        "kind": "filter",
        "id_col": "id",
        "sql": """
            SELECT id FROM read_parquet('styles_details.parquet')
            WHERE masterCategory.typeName = 'Apparel'
              AND subCategory.typeName = 'Topwear'
              AND price <= 1000
        """,
    },
    (10, "join_shoe_bottom"): {
        # (shoe, bottom) pairs surviving join1 = same brand+color, both
        # within price limits, both in their category.
        "kind": "join",
        "sql": """
            SELECT s.id || '-' || b.id AS id
            FROM read_parquet('styles_details.parquet') s,
                 read_parquet('styles_details.parquet') b
            WHERE s.masterCategory.typeName = 'Footwear' AND s.price <= 1000
              AND b.masterCategory.typeName = 'Apparel'
              AND b.subCategory.typeName = 'Bottomwear' AND b.price <= 1000
              AND s.brandName = b.brandName
              AND s.baseColour = b.baseColour
              AND s.baseColour IN ('Black', 'Blue', 'Red', 'White')
        """,
    },
    (10, "join_merged_top"): {
        # Cascaded: LHS is merged (shoe, bottom) pair. Reuse main GT
        # (shoe-bottom-top triples).
        "kind": "join_cascaded",
        "parts_per_id": 3,
        "left_parts": [0, 1],     # (shoe, bottom) ← left_df columns
        "right_parts": [2],       # (top)          ← right_df column
        "left_match_cols": ["id_left", "id_right"],
        "right_match_cols": ["id"],
    },

    # ── q11: 4 filters (category+black) + 3 joins (same brand) ───────
    (11, "filter_footwear"): {
        "kind": "filter",
        "id_col": "id",
        "sql": """
            SELECT id FROM read_parquet('styles_details.parquet')
            WHERE masterCategory.typeName = 'Footwear' AND baseColour = 'Black'
        """,
    },
    (11, "filter_bottomwear"): {
        "kind": "filter",
        "id_col": "id",
        "sql": """
            SELECT id FROM read_parquet('styles_details.parquet')
            WHERE masterCategory.typeName = 'Apparel'
              AND subCategory.typeName = 'Bottomwear'
              AND articleType.typeName <> 'Swimwear'
              AND baseColour = 'Black'
        """,
    },
    (11, "filter_topwear"): {
        "kind": "filter",
        "id_col": "id",
        "sql": """
            SELECT id FROM read_parquet('styles_details.parquet')
            WHERE masterCategory.typeName = 'Apparel'
              AND subCategory.typeName = 'Topwear'
              AND articleType.typeName <> 'Swimwear'
              AND baseColour = 'Black'
        """,
    },
    (11, "filter_accessories"): {
        "kind": "filter",
        "id_col": "id",
        "sql": """
            SELECT id FROM read_parquet('styles_details.parquet')
            WHERE masterCategory.typeName = 'Accessories'
              AND subCategory.typeName IN ('Watches', 'Jewellery', 'Bags')
              AND price <= 500
        """,
    },
    (11, "join_shoe_accessory"): {
        "kind": "join",
        "sql": """
            SELECT s.id || '-' || a.id AS id
            FROM read_parquet('styles_details.parquet') s,
                 read_parquet('styles_details.parquet') a
            WHERE s.masterCategory.typeName = 'Footwear' AND s.baseColour = 'Black'
              AND a.masterCategory.typeName = 'Accessories'
              AND a.subCategory.typeName IN ('Watches', 'Jewellery', 'Bags')
              AND a.price <= 500
              AND s.brandName = a.brandName
        """,
    },
    (11, "join_bottom_top"): {
        "kind": "join",
        "sql": """
            SELECT b.id || '-' || t.id AS id
            FROM read_parquet('styles_details.parquet') b,
                 read_parquet('styles_details.parquet') t
            WHERE b.masterCategory.typeName = 'Apparel'
              AND b.subCategory.typeName = 'Bottomwear'
              AND b.articleType.typeName <> 'Swimwear'
              AND b.baseColour = 'Black'
              AND t.masterCategory.typeName = 'Apparel'
              AND t.subCategory.typeName = 'Topwear'
              AND t.articleType.typeName <> 'Swimwear'
              AND t.baseColour = 'Black'
              AND b.brandName = t.brandName
        """,
    },
    (11, "join_merged_merged"): {
        # Cascaded: LHS=merged(shoe,acc), RHS=merged(bot,top). Main GT
        # format "shoe-bot-top-acc" (positions 0..3).
        "kind": "join_cascaded",
        "parts_per_id": 4,
        "left_parts": [0, 3],     # (shoe, accessory) — from join1
        "right_parts": [1, 2],    # (bottom, top)     — from join2
        "left_match_cols": ["id_left", "id_right"],
        "right_match_cols": ["id_left", "id_right"],
    },

    # ── q12: single filter (brand Adidas or Puma) ────────────────────
    # Can't use main_gt (returns JSON-object strings, not raw ids).
    (12, "filter_brand"): {
        "kind": "filter",
        "id_col": "id",
        "sql": """
            SELECT id FROM read_parquet('styles_details.parquet')
            WHERE lower(brandName) IN ('adidas', 'puma')
        """,
    },

    # ── q13: single filter (8-predicate conjunction) ─────────────────
    (13, "filter"): {"kind": "main_gt", "id_col": "id"},

    # ── q14: single filter (white socks) + single join (id==id) ──────
    (14, "filter_white_socks"): {
        "kind": "filter",
        "id_col": "id",
        "sql": """
            SELECT id FROM read_parquet('styles_details.parquet')
            WHERE articleType.typeName = 'Socks' AND baseColour = 'White'
        """,
    },
    (14, "join"): {
        # Main GT for q14 returns plain ids (single col). The join pair
        # semantics = (product_id, image_id) with image_id==product_id.
        # Main GT is reused: each id becomes an (id, id) pair.
        "kind": "join_same_id",
    },
}


# ── Public loader API ───────────────────────────────────────────────────

def load_filter_seeds(
    query_id: int,
    op_id: str,
    df: pd.DataFrame,
    data_dir: str,
    *,
    id_col: str | None = None,
    n_pos: int = 5,
    n_neg: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Resolve SPECS entry and return seed rows as a DataFrame subset of ``df``.

    Matches GT ids (str-normalized so int↔str columns interop cleanly),
    picks up to ``n_pos`` positive + ``n_neg`` negative rows at random,
    and returns ``df.loc[...]``. Pass the result to
    ``sem_filter(..., seed_examples=<df subset>)``.
    """
    spec = _require_spec(query_id, op_id)
    sql = _resolve_filter_sql(spec, query_id)
    spec_id_col = id_col or spec.get("id_col", "id")

    if spec_id_col not in df.columns:
        raise ValueError(
            f"load_filter_seeds: column {spec_id_col!r} not in df "
            f"(cols={list(df.columns)[:10]}...)"
        )

    # Resolve positive id set via cache (str-normalised for type-agnostic match).
    if spec["kind"] == "filter":
        pos_ids = _cached_gt_ids(query_id, data_dir, spec_id_col, sql, tag=op_id)
    else:  # main_gt
        pos_ids = _load_gt_ids(query_id, data_dir, id_col=spec_id_col)
    pos_str = {str(x) for x in pos_ids}

    df_id_str = df[spec_id_col].astype(str)
    pos_mask = df_id_str.isin(pos_str)
    pos_df = df[pos_mask]
    neg_df = df[~pos_mask]

    n_pos_actual = min(n_pos, len(pos_df))
    n_neg_actual = min(n_neg, len(neg_df))
    pos_sample = pos_df.sample(n=n_pos_actual, random_state=random_state)
    neg_sample = neg_df.sample(n=n_neg_actual, random_state=random_state)
    return pd.concat([pos_sample, neg_sample])


def load_join_seeds(
    query_id: int,
    op_id: str,
    left_df: pd.DataFrame,
    right_df: pd.DataFrame,
    data_dir: str,
    *,
    left_id_col: str = "id",
    right_id_col: str = "id",
    n_pos: int = 5,
    n_neg: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Resolve SPECS entry and return a row-aligned (left_seed_df,
    right_seed_df) pair of DataFrames suitable for ``sem_join(...,
    seed_examples=(left, right))``.

    Handles ``"join"`` (aux SQL), ``"main_gt"`` (``"left-right"`` id
    strings), and ``"join_same_id"`` (single-id pairs).
    """
    spec = _require_spec(query_id, op_id)
    pairs = _resolve_join_positive_pairs(spec, query_id, op_id, data_dir)

    left_id_str = left_df[left_id_col].astype(str)
    right_id_str = right_df[right_id_col].astype(str)
    left_set = set(left_id_str)
    right_set = set(right_id_str)

    # Presence-filter and build positives
    viable_pos = [(l, r) for (l, r) in pairs if l in left_set and r in right_set]
    rng = random.Random(random_state)
    pos_pair_strs = rng.sample(viable_pos, min(n_pos, len(viable_pos)))

    # Random negatives (not in positive pair set)
    gt_pair_set = set(pairs)
    left_ids = left_id_str.tolist()
    right_ids = right_id_str.tolist()
    neg_pair_strs: list[tuple[str, str]] = []
    attempts = 0
    while (
        len(neg_pair_strs) < n_neg
        and attempts < n_neg * 50
        and left_ids and right_ids
    ):
        l = rng.choice(left_ids)
        r = rng.choice(right_ids)
        attempts += 1
        if (l, r) in gt_pair_set:
            continue
        neg_pair_strs.append((l, r))

    all_pairs = pos_pair_strs + neg_pair_strs

    # Resolve pairs to actual DataFrame indices (first match wins on ties).
    left_indices: list[Any] = []
    right_indices: list[Any] = []
    for (l, r) in all_pairs:
        l_hits = left_df.index[left_id_str == l].tolist()
        r_hits = right_df.index[right_id_str == r].tolist()
        if not l_hits or not r_hits:
            continue  # shouldn't happen post-filter, defensive
        left_indices.append(l_hits[0])
        right_indices.append(r_hits[0])

    return left_df.loc[left_indices].copy(), right_df.loc[right_indices].copy()


def load_cascaded_join_seeds(
    query_id: int,
    op_id: str,
    left_df: pd.DataFrame,
    right_df: pd.DataFrame,
    data_dir: str,
    *,
    n_pos: int = 5,
    n_neg: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cascaded-join seeds returned as a row-aligned (left, right)
    DataFrame pair.

    Applies to joins whose LHS (and/or RHS) is itself a merged df from
    a prior join, with composite keys across multiple columns (e.g.
    ``id_left``, ``id_right``). The SPECS entry declares which positions
    in the main-GT tuple correspond to LHS / RHS components; this
    loader:

      1. Pulls the main-GT tuple set from disk cache
      2. Filters to tuples whose LHS / RHS components both exist in the
         materialized ``left_df`` / ``right_df``
      3. Samples positives, constructs matched negatives from random
         materialized pairs not in the positive tuple set
      4. Looks up the corresponding DataFrame indices on each side and
         returns ``left_df.loc[...]``, ``right_df.loc[...]`` — ready
         for ``sem_join(..., seed_examples=(left, right))``.
    """
    spec = _require_spec(query_id, op_id)
    if spec["kind"] != "join_cascaded":
        raise ValueError(
            f"SPEC ({query_id}, {op_id}) is kind={spec['kind']!r}, "
            f"expected 'join_cascaded'"
        )

    parts_per_id = spec["parts_per_id"]
    left_parts: list[int] = spec["left_parts"]
    right_parts: list[int] = spec["right_parts"]
    left_match: list[str] = spec["left_match_cols"]
    right_match: list[str] = spec["right_match_cols"]

    if len(left_parts) != len(left_match):
        raise ValueError(
            f"({query_id}, {op_id}): left_parts has {len(left_parts)} "
            f"positions but left_match_cols has {len(left_match)}"
        )
    if len(right_parts) != len(right_match):
        raise ValueError(
            f"({query_id}, {op_id}): right_parts has {len(right_parts)} "
            f"positions but right_match_cols has {len(right_match)}"
        )

    raw_ids = _load_gt_ids(query_id, data_dir, id_col="id")
    tuples: list[tuple[int, ...]] = []
    for s in raw_ids:
        if not isinstance(s, str):
            continue
        parts = s.split("-")
        if len(parts) != parts_per_id:
            continue
        try:
            tuples.append(tuple(int(p) for p in parts))
        except ValueError:
            continue

    left_present = _materialized_key_set(left_df, left_match)
    right_present = _materialized_key_set(right_df, right_match)

    def _left_key(t: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(t[i] for i in left_parts)

    def _right_key(t: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(t[i] for i in right_parts)

    viable_pos = [
        t for t in tuples
        if _left_key(t) in left_present and _right_key(t) in right_present
    ]
    gt_tuple_set = set(tuples)

    rng = random.Random(random_state)
    pos_pick = rng.sample(viable_pos, min(n_pos, len(viable_pos)))

    left_materialized = list(left_present)
    right_materialized = list(right_present)
    neg_pick: list[tuple[int, ...]] = []
    attempts = 0
    while (
        len(neg_pick) < n_neg and attempts < n_neg * 50
        and left_materialized and right_materialized
    ):
        lk = rng.choice(left_materialized)
        rk = rng.choice(right_materialized)
        attempts += 1
        t = [0] * parts_per_id
        for slot, v in zip(left_parts, lk):
            t[slot] = v
        for slot, v in zip(right_parts, rk):
            t[slot] = v
        tup = tuple(t)
        if tup in gt_tuple_set:
            continue
        neg_pick.append(tup)

    # Precompute composite keys on each df for O(1) index lookup.
    left_keys = left_df[left_match].astype(int).apply(tuple, axis=1)
    right_keys = right_df[right_match].astype(int).apply(tuple, axis=1)

    left_indices: list[Any] = []
    right_indices: list[Any] = []
    for t in pos_pick + neg_pick:
        l_key = tuple(int(t[i]) for i in left_parts)
        r_key = tuple(int(t[i]) for i in right_parts)
        l_hits = left_df.index[left_keys == l_key].tolist()
        r_hits = right_df.index[right_keys == r_key].tolist()
        if not l_hits or not r_hits:
            continue
        left_indices.append(l_hits[0])
        right_indices.append(r_hits[0])

    return left_df.loc[left_indices].copy(), right_df.loc[right_indices].copy()


# ── Precompute entry point ──────────────────────────────────────────────

def precompute_all(data_dir: str, *, verbose: bool = False) -> dict[str, Any]:
    """Execute every SPEC's SQL against ``data_dir`` and write the
    result to its JSON cache file. Idempotent: skips already-populated
    entries.

    Returns a summary dict mapping each (query_id, op_id) to its status
    (``"hit"`` if cached, ``"miss"`` if newly computed, ``"error:..."``
    on failure).
    """
    summary: dict[str, Any] = {}

    # Some SPECs delegate to the main GT; we load that first to ensure
    # its cache exists for cascaded entries.
    needed_main_gts = set()
    for (qid, op_id), spec in SPECS.items():
        if spec.get("kind") in {"main_gt", "join_cascaded", "join_same_id"} \
                or spec.get("source") == "main_gt":
            needed_main_gts.add(qid)

    for qid in sorted(needed_main_gts):
        key = f"q{qid}:main_gt"
        path = _seed_cache_path(qid, data_dir, "id", "gt")
        if os.path.exists(path):
            summary[key] = "hit"
            continue
        try:
            _load_gt_ids(qid, data_dir, id_col="id")
            summary[key] = "miss"
            if verbose:
                print(f"[precompute] {key} -> {path}")
        except Exception as e:  # noqa: BLE001 — log + continue
            summary[key] = f"error:{e}"
            if verbose:
                print(f"[precompute] {key} FAILED: {e}")

    # Op-specific specs with their own SQL.
    for (qid, op_id), spec in SPECS.items():
        key = f"q{qid}:{op_id}"
        kind = spec.get("kind")
        if kind in {"main_gt", "join_cascaded", "join_same_id"}:
            # Data sourced from main GT already handled above.
            summary[key] = summary.get(f"q{qid}:main_gt", "hit")
            continue

        path = _seed_cache_path(qid, data_dir, spec.get("id_col", "id"), op_id)
        if os.path.exists(path):
            summary[key] = "hit"
            continue

        try:
            _cached_gt_ids(
                qid, data_dir, spec.get("id_col", "id"),
                spec["sql"], tag=op_id,
            )
            summary[key] = "miss"
            if verbose:
                print(f"[precompute] {key} -> {path}")
        except Exception as e:  # noqa: BLE001
            summary[key] = f"error:{e}"
            if verbose:
                print(f"[precompute] {key} FAILED: {e}")

    return summary


# ── Internal helpers ────────────────────────────────────────────────────

def _require_spec(query_id: int, op_id: str) -> dict[str, Any]:
    key = (query_id, op_id)
    if key not in SPECS:
        raise KeyError(
            f"No SPEC registered for (query_id={query_id}, op_id={op_id!r}). "
            f"Available op_ids for q{query_id}: "
            f"{[k[1] for k in SPECS if k[0] == query_id]}"
        )
    return SPECS[key]


def _resolve_filter_sql(spec: dict[str, Any], query_id: int) -> str:
    """Return the filter SQL for a spec — reading main GT from toml if
    the spec delegates via ``kind == 'main_gt'``."""
    if spec["kind"] == "filter":
        return spec["sql"]
    if spec["kind"] == "main_gt":
        return _load_main_gt_sql(query_id)
    raise ValueError(
        f"Spec kind {spec['kind']!r} not loadable as filter seeds"
    )


def _load_main_gt_sql(query_id: int) -> str:
    """Read the query's top-level ``ground_truth`` SQL from the toml."""
    import tomllib

    from pathlib import Path
    toml_path = Path(__file__).resolve().parents[2] / "specs" / "ecomm" / f"q{query_id}.toml"
    with open(toml_path, "rb") as f:
        spec = tomllib.load(f)
    return spec["definition"]["ground_truth"]


def _resolve_join_positive_pairs(
    spec: dict[str, Any], query_id: int, op_id: str, data_dir: str,
) -> list[tuple[Any, Any]]:
    """Return positive (left_id, right_id) pair list for the spec."""
    kind = spec["kind"]

    if kind == "join":
        # Spec provides aux SQL returning id="left-right" strings.
        cached = _cached_gt_ids(
            query_id, data_dir, "id", spec["sql"], tag=op_id,
        )
        pairs = []
        for s in cached:
            if not isinstance(s, str) or "-" not in s:
                continue
            l, r = s.split("-", 1)
            pairs.append((l, r))
        return pairs

    if kind == "main_gt":
        # Main GT returns "left-right" strings already (q7/q8/q9).
        ids = _load_gt_ids(query_id, data_dir, id_col="id")
        pairs = []
        for s in ids:
            if not isinstance(s, str) or "-" not in s:
                continue
            l, r = s.split("-", 1)
            pairs.append((l, r))
        return pairs

    if kind == "join_same_id":
        # Main GT returns single-id rows; pair is (id, id).
        ids = _load_gt_ids(query_id, data_dir, id_col="id")
        return [(str(i), str(i)) for i in ids]

    raise ValueError(
        f"Spec kind {kind!r} not loadable as join seeds. "
        f"For cascaded joins, use load_cascaded_join_seeds()."
    )


def _materialized_key_set(df: pd.DataFrame, cols: list[str]) -> set[tuple]:
    """Set of materialized tuple-keys from ``cols`` of ``df`` (ints)."""
    sub = df[cols].astype(int)
    return {tuple(row) for row in sub.itertuples(index=False, name=None)}
