"""
orchestrator.py
─────────────────────────────
CadenzaOrchestrator — top-level coordinator.

Public API:
    sem_filter(instruction, df, cols, cadenza_config) -> (DataFrame, dict)
    sem_join(l1, l2, instruction, left_on_map, right_on_map, cadenza_config) -> (DataFrame, dict)
    sem_map(instruction, df, suffix, cols, cadenza_config) -> (DataFrame, dict)
    sem_extract(df, input_cols, output_cols, cadenza_config) -> (DataFrame, dict)
    sem_agg(instruction, df, cols, group_by, suffix, cadenza_config) -> (DataFrame, dict)
    sem_topk(instruction, df, k, cols, cadenza_config) -> (DataFrame, dict)
"""
from __future__ import annotations

import json
import logging
import time
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from cadenza.adapters.types import Message
from cadenza.catalog.catalog import CadenzaCatalog
from cadenza.common.config import CadenzaConfig
from cadenza.common.constants import TRACK_ID_COL
from cadenza.common.physical import PhysicalPlan
from cadenza.evaluator.evaluators import (
    EmptyGroundTruthPenaltyEvaluator,
    GenerationTokenF1Evaluator,
    RetrievalF1Evaluator,
)
from cadenza.execution.engine import CadenzaEngine
from cadenza.planner.logical.enumerator import RuleEnumerator
from cadenza.planner.logical.logical_planner import LogicalPlanner
from cadenza.planner.physical.config import PhysicalConfig
from cadenza.planner.physical.physical_planner import PhysicalPlanner

logger = logging.getLogger(__name__)

_INTERNAL_MAP_COL = "map_output"
_INPUT_TABLE = "input"


# ── LMAdapter bridge ──────────────────────────────────────────────────────────

class _LMAdapterBridge:
    """Wraps LLMAdapter.generate() → LMAdapter.complete() for LogicalPlanner."""

    def __init__(self, lm: Any) -> None:
        self._lm = lm

    def complete(self, system: str, user: str) -> str:
        batch = [[
            Message(role="system", content=system),
            Message(role="user", content=user),
        ]]
        result = self._lm.generate(batch)
        return result.outputs[0] if result.outputs else ""


# ── Orchestrator ──────────────────────────────────────────────────────────────

class CadenzaOrchestrator:
    """End-to-end semantic query orchestrator.

    Wires together LogicalPlanner → RuleEnumerator → PhysicalPlanner →
    CadenzaEngine into three high-level operations.

    Args:
        catalog : CadenzaCatalog with registered operators.
        config  : CadenzaConfig driving planner construction.
                  config.logical.planning_model must be set to an LLMAdapter
                  (generate interface) for sem_filter/sem_map/sem_join to work.
        rm      : ResourceManager (for local model tools and cost tracking).
    """

    def __init__(
        self,
        catalog: CadenzaCatalog,
        config: Optional[CadenzaConfig] = None,
        rm: Any = None,
    ) -> None:
        self.catalog = catalog
        self.config = config or CadenzaConfig.default()
        self.rm = rm
        self._enumerator = RuleEnumerator(catalog)

        # Build execution engine
        self.execution_engine = CadenzaEngine(catalog, rm=rm)

        # Build logical planner — wraps LLMAdapter.generate() → complete() bridge
        planning_model = self.config.logical.planning_model
        if planning_model is not None:
            lm = _LMAdapterBridge(planning_model)
        else:
            lm = None
        self.logical_planner = LogicalPlanner(
            catalog,
            lm=lm,
            max_retries=self.config.logical.n_loops,
        )

        # Build physical planner
        self.physical_planner = PhysicalPlanner(
            catalog,
            config=self.config.physical,
            engine=self.execution_engine,
            rm=rm,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    @staticmethod
    def is_optimization_available(
        df: pd.DataFrame,
        config: Optional[CadenzaConfig],
        df_2: Optional[pd.DataFrame] = None,
    ) -> bool:
        """Return False when direct execution is preferred (small data or no config)."""
        if config is None:
            return False

        threshold = config.common.direct_exec_threshold
        model = config.common.direct_exec_model

        if threshold <= 0 or model is None:
            return True

        input_size = len(df) * len(df_2) if df_2 is not None else len(df)
        return input_size > threshold

    def _should_use_direct_exec(
        self,
        df: pd.DataFrame,
        config: CadenzaConfig,
    ) -> bool:
        """Return True when data is small enough to skip the optimization pipeline."""
        model = config.common.direct_exec_model
        threshold = config.common.direct_exec_threshold
        if model is None or threshold <= 0:
            return False
        return len(df) <= threshold

    def _direct_filter(
        self,
        instruction: str,
        df: pd.DataFrame,
        cols: List[str],
        model: Any,
    ) -> pd.DataFrame:
        """Run filter directly via LLM — no planning or optimization."""
        docs = _df_to_docs(df, cols)
        prompts = [
            [Message(
                role="user",
                content=(
                    f"Instruction: {instruction}\n\n"
                    f"Row: {json.dumps(doc, ensure_ascii=False)}\n\n"
                    "Answer with exactly 'true' or 'false'."
                ),
            )]
            for doc in docs
        ]
        result = model.generate(prompts)
        keep = ["true" in r.lower() for r in result.outputs]
        return df[keep].copy()

    def _direct_map(
        self,
        instruction: str,
        df: pd.DataFrame,
        cols: List[str],
        model: Any,
        suffix: str,
    ) -> pd.DataFrame:
        """Run map directly via LLM — no planning or optimization."""
        docs = _df_to_docs(df, cols)
        prompts = [
            [Message(
                role="user",
                content=(
                    f"Instruction: {instruction}\n\n"
                    f"Row: {json.dumps(doc, ensure_ascii=False)}\n\n"
                    "Output:"
                ),
            )]
            for doc in docs
        ]
        result = model.generate(prompts)
        out = df.copy()
        out[suffix] = result.outputs
        return out

    def sem_filter(
        self,
        instruction: str,
        df: pd.DataFrame,
        cols: Optional[List[str]] = None,
        cadenza_config: Optional[CadenzaConfig] = None,
    ) -> Tuple[pd.DataFrame, dict]:
        """Semantically filter rows of df that satisfy instruction.

        Returns:
            (filtered_df, stats_dict)
        """
        config = cadenza_config or self.config

        df_tracked = df.copy()
        if TRACK_ID_COL not in df_tracked.columns:
            df_tracked[TRACK_ID_COL] = df_tracked.index.tolist()

        processing_cols = [c for c in (cols or list(df.columns)) if c != TRACK_ID_COL]

        # Direct execution path: bypass optimization for small inputs
        if self._should_use_direct_exec(df, config):
            direct_model = config.common.direct_exec_model
            filtered = self._direct_filter(instruction, df_tracked, processing_cols, direct_model)
            if TRACK_ID_COL not in df.columns:
                filtered = filtered.drop(columns=[TRACK_ID_COL], errors="ignore")
            return filtered.reset_index(drop=True), {"direct_exec": True}

        processing_cols_with_id = processing_cols + [TRACK_ID_COL]

        # Synthesize oracle validation data
        validation_data, ground_truth_data = self._synthesize_filter_validation_data(
            df=df_tracked,
            instruction=instruction,
            cols=processing_cols,
            config=config,
        )

        # Build few-shot enriched instruction
        pos_docs, neg_docs = [], []
        if validation_data is not None and not validation_data.empty and ground_truth_data is not None:
            if not ground_truth_data.empty:
                pos_sample = ground_truth_data.sample(n=min(len(ground_truth_data), 3), random_state=42)
                neg_mask = ~validation_data[TRACK_ID_COL].isin(ground_truth_data[TRACK_ID_COL])
                neg_df = validation_data[neg_mask]
                neg_sample = neg_df.sample(n=min(len(neg_df), 3), random_state=42) if len(neg_df) > 0 else pd.DataFrame()
                pos_docs = _df_to_docs(pos_sample, processing_cols)
                neg_docs = _df_to_docs(neg_sample, processing_cols) if not neg_sample.empty else []
            else:
                neg_sample = validation_data.sample(n=min(len(validation_data), 3), random_state=42)
                neg_docs = _df_to_docs(neg_sample, processing_cols)

        enriched_instruction = self._construct_fewshot_filter_prompt(instruction, pos_docs, neg_docs)

        # Default evaluator
        if config.physical.quality_evaluator is None:
            if ground_truth_data is None or ground_truth_data.empty:
                config.physical.quality_evaluator = EmptyGroundTruthPenaltyEvaluator(base=0.5, tau=5.0)
            else:
                config.physical.quality_evaluator = RetrievalF1Evaluator()

        processing_df = df_tracked[processing_cols_with_id]
        table_schemas = {_INPUT_TABLE: processing_cols_with_id}

        result_df, stats = self._run_pipeline(
            instruction=enriched_instruction,
            df=processing_df,
            table_schemas=table_schemas,
            validation_data=validation_data,
            ground_truth_data=ground_truth_data,
            config=config,
        )

        if result_df.empty:
            return df.iloc[:0].copy(), stats

        surviving_ids = set(result_df[TRACK_ID_COL].tolist())
        final_df = df_tracked[df_tracked[TRACK_ID_COL].isin(surviving_ids)].copy()

        # Remove injected track_id if it wasn't in original df
        if TRACK_ID_COL not in df.columns:
            final_df = final_df.drop(columns=[TRACK_ID_COL])

        return final_df.reset_index(drop=True), stats

    def sem_map(
        self,
        instruction: str,
        df: pd.DataFrame,
        suffix: str = "_map",
        cols: Optional[List[str]] = None,
        cadenza_config: Optional[CadenzaConfig] = None,
    ) -> Tuple[pd.DataFrame, dict]:
        """Semantically generate a new column for each row.

        Returns:
            (df_with_suffix_col, stats_dict)
        """
        config = cadenza_config or self.config

        df_tracked = df.copy()
        if TRACK_ID_COL not in df_tracked.columns:
            df_tracked[TRACK_ID_COL] = df_tracked.index.tolist()

        processing_cols = [c for c in (cols or list(df.columns)) if c != TRACK_ID_COL]

        # Direct execution path: bypass optimization for small inputs
        if self._should_use_direct_exec(df, config):
            direct_model = config.common.direct_exec_model
            result = self._direct_map(instruction, df_tracked, processing_cols, direct_model, suffix)
            if TRACK_ID_COL not in df.columns:
                result = result.drop(columns=[TRACK_ID_COL], errors="ignore")
            return result.reset_index(drop=True), {"direct_exec": True}

        processing_cols_with_id = processing_cols + [TRACK_ID_COL]

        # Synthesize validation data
        validation_data, ground_truth_data = self._synthesize_map_validation_data(
            df=df_tracked,
            instruction=instruction,
            cols=processing_cols,
            config=config,
        )

        # Few-shot enrichment
        fewshot_docs, fewshot_answers = [], []
        if ground_truth_data is not None and not ground_truth_data.empty:
            if _INTERNAL_MAP_COL in ground_truth_data.columns:
                sample = ground_truth_data.sample(n=min(len(ground_truth_data), 3), random_state=42)
                fewshot_docs = _df_to_docs(sample, processing_cols)
                fewshot_answers = sample[_INTERNAL_MAP_COL].tolist()

        enriched_instruction = self._construct_fewshot_map_prompt(instruction, fewshot_docs, fewshot_answers)

        # Default evaluator
        if config.physical.quality_evaluator is None:
            config.physical.quality_evaluator = GenerationTokenF1Evaluator(target_col=_INTERNAL_MAP_COL)

        processing_df = df_tracked[processing_cols_with_id]
        output_cols = processing_cols_with_id + [_INTERNAL_MAP_COL]
        table_schemas = {_INPUT_TABLE: processing_cols_with_id}

        result_df, stats = self._run_pipeline(
            instruction=enriched_instruction,
            df=processing_df,
            table_schemas=table_schemas,
            validation_data=validation_data,
            ground_truth_data=ground_truth_data,
            config=config,
        )

        final_df = df.copy()

        if result_df.empty:
            final_df[suffix] = None
        else:
            # Find target column: prefer _INTERNAL_MAP_COL, else last new column
            target_col = _INTERNAL_MAP_COL
            if target_col not in result_df.columns:
                new_cols = [c for c in result_df.columns if c not in set(processing_cols_with_id)]
                target_col = new_cols[-1] if new_cols else None

            if target_col and TRACK_ID_COL in result_df.columns:
                map_result = result_df[[TRACK_ID_COL, target_col]].rename(columns={target_col: suffix})
                if TRACK_ID_COL not in final_df.columns:
                    final_df[TRACK_ID_COL] = final_df.index.tolist()
                final_df = final_df.merge(map_result, on=TRACK_ID_COL, how="left")
                if TRACK_ID_COL not in df.columns:
                    final_df = final_df.drop(columns=[TRACK_ID_COL])
            else:
                final_df[suffix] = None

        return final_df.reset_index(drop=True), stats

    def sem_join(
        self,
        l1: pd.DataFrame,
        l2: pd.DataFrame,
        instruction: str,
        left_on_map: Dict[str, str],
        right_on_map: Dict[str, str],
        cadenza_config: Optional[CadenzaConfig] = None,
    ) -> Tuple[pd.DataFrame, dict]:
        """Semantically join l1 and l2 on rows where instruction holds.

        left_on_map  : {original_col: projected_col} for l1
        right_on_map : {original_col: projected_col} for l2

        Returns:
            (joined_df with :left/:right suffixes, stats_dict)
        """
        config = cadenza_config or CadenzaConfig.default()

        l1_full = l1.copy()
        l2_full = l2.copy()
        l1_full["_left_id"] = l1_full.index.tolist()
        l2_full["_right_id"] = l2_full.index.tolist()

        real_left_cols = list(left_on_map.keys())
        real_right_cols = list(right_on_map.keys())

        l1_proj = l1_full[real_left_cols + ["_left_id"]].rename(columns=left_on_map)
        l2_proj = l2_full[real_right_cols + ["_right_id"]].rename(columns=right_on_map)

        cartesian_df = pd.merge(l1_proj, l2_proj, how="cross")
        semantic_cols = [c for c in cartesian_df.columns if c not in {"_left_id", "_right_id"}]

        # Inject TRACK_ID_COL so sem_filter preserves original cartesian row indices.
        cartesian_semantic = cartesian_df[semantic_cols].copy()
        cartesian_semantic[TRACK_ID_COL] = cartesian_semantic.index.tolist()

        filtered_result_df, stats = self.sem_filter(
            instruction=instruction,
            df=cartesian_semantic,
            cols=semantic_cols,
            cadenza_config=config,
        )

        if filtered_result_df.empty:
            return self._create_empty_result_schema(l1, l2), stats

        # Recover original cartesian row indices via TRACK_ID_COL.
        surviving_ids = set(filtered_result_df[TRACK_ID_COL].tolist())
        matched_ids = (
            cartesian_df[cartesian_df.index.isin(surviving_ids)][["_left_id", "_right_id"]]
            .reset_index(drop=True)
        )

        l1_final = _apply_suffixes(l1_full, l2_full, "left")
        l2_final = _apply_suffixes(l2_full, l1_full, "right")

        final_df = (
            matched_ids
            .merge(l1_final, on="_left_id", how="left")
            .merge(l2_final, on="_right_id", how="left")
            .drop(columns=["_left_id", "_right_id"])
            .reset_index(drop=True)
        )
        return final_df, stats

    # ── sem_extract ────────────────────────────────────────────────────────

    def _direct_extract(
        self,
        df: pd.DataFrame,
        input_cols: List[str],
        output_cols: Dict[str, Optional[str]],
        model: Any,
    ) -> pd.DataFrame:
        """Run extract directly via LLM — no planning or optimization."""
        docs = _df_to_docs(df, input_cols)
        col_spec = ", ".join(
            f'"{k}": {v or "extract value"}' for k, v in output_cols.items()
        )
        prompts = [
            [Message(
                role="user",
                content=(
                    f"Extract the following fields from the given text.\n"
                    f"Fields: {col_spec}\n\n"
                    f"Text: {json.dumps(doc, ensure_ascii=False)}\n\n"
                    f"Respond with ONLY a JSON object containing the fields."
                ),
            )]
            for doc in docs
        ]
        result = model.generate(prompts)
        out = df.copy()
        for col_name in output_cols:
            out[col_name] = None

        for i, raw in enumerate(result.outputs):
            try:
                parsed = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                # Try to extract JSON from the response
                start = raw.find("{")
                end = raw.rfind("}") + 1
                if start >= 0 and end > start:
                    try:
                        parsed = json.loads(raw[start:end])
                    except (json.JSONDecodeError, TypeError):
                        parsed = {}
                else:
                    parsed = {}
            for col_name in output_cols:
                if col_name in parsed:
                    out.at[out.index[i], col_name] = parsed[col_name]
        return out

    def sem_extract(
        self,
        df: pd.DataFrame,
        input_cols: List[str],
        output_cols: Dict[str, Optional[str]],
        cadenza_config: Optional[CadenzaConfig] = None,
    ) -> Tuple[pd.DataFrame, dict]:
        """Extract structured fields from each row into new columns.

        Args:
            df         : Input DataFrame.
            input_cols : Columns to read from.
            output_cols: {field_name: description_or_None} to extract.

        Returns:
            (df_with_new_columns, stats_dict)
        """
        config = cadenza_config or self.config
        model = config.common.direct_exec_model
        if model is None:
            model = config.logical.planning_model

        if model is None:
            raise ValueError("sem_extract requires at least one model configured "
                             "(direct_exec_model or planning_model)")

        result = self._direct_extract(df, input_cols, output_cols, model)
        return result.reset_index(drop=True), {"direct_exec": True}

    # ── sem_agg ──────────────────────────────────────────────────────────

    def _direct_agg(
        self,
        instruction: str,
        docs: List[str],
        model: Any,
        batch_size: int = 10,
    ) -> str:
        """Hierarchical tree-reduce aggregation via LLM."""
        if not docs:
            return ""

        current_docs = list(docs)
        tree_level = 0

        while len(current_docs) > 1:
            batches = []
            for i in range(0, len(current_docs), batch_size):
                batch = current_docs[i:i + batch_size]
                batches.append(batch)

            prompts = []
            for batch in batches:
                if tree_level == 0:
                    context = "\n".join(
                        f"Document {j+1}: {d}" for j, d in enumerate(batch)
                    )
                    prompt_text = (
                        f"Combine the following documents to answer the instruction.\n\n"
                        f"Context:\n{context}\n\n"
                        f"Instruction: {instruction}\n\nAnswer:"
                    )
                else:
                    context = "\n".join(
                        f"Source {j+1}: {d}" for j, d in enumerate(batch)
                    )
                    prompt_text = (
                        f"Combine the following summaries to answer the instruction.\n\n"
                        f"Context:\n{context}\n\n"
                        f"Instruction: {instruction}\n\nAnswer:"
                    )
                prompts.append([Message(role="user", content=prompt_text)])

            result = model.generate(prompts)
            current_docs = list(result.outputs)
            tree_level += 1

        return current_docs[0]

    def sem_agg(
        self,
        instruction: str,
        df: pd.DataFrame,
        cols: Optional[List[str]] = None,
        group_by: Optional[List[str]] = None,
        suffix: str = "_output",
        cadenza_config: Optional[CadenzaConfig] = None,
    ) -> Tuple[pd.DataFrame, dict]:
        """Semantically aggregate (reduce) rows into a summary.

        Args:
            instruction: Natural language aggregation instruction.
            df         : Input DataFrame.
            cols       : Columns to include in aggregation context.
            group_by   : Optional grouping columns.
            suffix     : Output column name.

        Returns:
            (df_with_one_row_per_group, stats_dict)
        """
        config = cadenza_config or self.config
        model = config.common.direct_exec_model
        if model is None:
            model = config.logical.planning_model
        if model is None:
            raise ValueError("sem_agg requires at least one model configured")

        processing_cols = cols or [c for c in df.columns if c not in (group_by or [])]

        if group_by:
            results = []
            for group_name, group_df in df.groupby(group_by):
                docs = _df_to_text_list(group_df, processing_cols)
                summary = self._direct_agg(instruction, docs, model)
                row = {suffix: summary}
                if isinstance(group_by, list) and len(group_by) == 1:
                    # groupby with single key returns scalar, not tuple
                    row[group_by[0]] = group_name if not isinstance(group_name, tuple) else group_name[0]
                elif isinstance(group_by, list):
                    for col_name, val in zip(group_by, group_name):
                        row[col_name] = val
                results.append(row)
            return pd.DataFrame(results).reset_index(drop=True), {"direct_exec": True, "groups": len(results)}

        docs = _df_to_text_list(df, processing_cols)
        summary = self._direct_agg(instruction, docs, model)
        return pd.DataFrame([{suffix: summary}]), {"direct_exec": True}

    # ── sem_topk ─────────────────────────────────────────────────────────

    def _pairwise_compare(
        self,
        doc1: Dict,
        doc2: Dict,
        instruction: str,
        model: Any,
    ) -> bool:
        """Return True if doc1 ranks higher than doc2 for the instruction."""
        prompt = [Message(
            role="user",
            content=(
                f"Question: {instruction}\n\n"
                f"Document 1:\n{json.dumps(doc1, ensure_ascii=False)}\n\n"
                f"Document 2:\n{json.dumps(doc2, ensure_ascii=False)}\n\n"
                "Which document is more relevant? "
                "Answer with exactly 'Document 1' or 'Document 2'."
            ),
        )]
        result = model.generate([prompt])
        return "1" in result.outputs[0].split("Document")[-1] if "Document" in result.outputs[0] else "1" in result.outputs[0]

    def _batch_pairwise_compare(
        self,
        pairs: List[Tuple[Dict, Dict]],
        instruction: str,
        model: Any,
    ) -> List[bool]:
        """Compare multiple pairs in a single batch call."""
        prompts = [
            [Message(
                role="user",
                content=(
                    f"Question: {instruction}\n\n"
                    f"Document 1:\n{json.dumps(d1, ensure_ascii=False)}\n\n"
                    f"Document 2:\n{json.dumps(d2, ensure_ascii=False)}\n\n"
                    "Which document is more relevant? "
                    "Answer with exactly 'Document 1' or 'Document 2'."
                ),
            )]
            for d1, d2 in pairs
        ]
        result = model.generate(prompts)
        results = []
        for output in result.outputs:
            if "Document" in output:
                results.append("1" in output.split("Document")[-1])
            else:
                results.append("1" in output)
        return results

    def _quicksort_topk(
        self,
        docs: List[Dict],
        instruction: str,
        k: int,
        model: Any,
    ) -> List[int]:
        """Quicksort-based top-K selection using pairwise LLM comparisons."""
        import random

        indexes = list(range(len(docs)))

        def partition(lo: int, hi: int) -> int:
            pivot_idx = random.randint(lo, hi)
            pivot = docs[indexes[pivot_idx]]
            indexes[pivot_idx], indexes[hi] = indexes[hi], indexes[pivot_idx]

            pairs = [(docs[indexes[j]], pivot) for j in range(lo, hi)]
            if pairs:
                comparisons = self._batch_pairwise_compare(pairs, instruction, model)
            else:
                comparisons = []

            i = lo - 1
            for j, is_better in enumerate(comparisons, start=lo):
                if is_better:
                    i += 1
                    indexes[i], indexes[j] = indexes[j], indexes[i]
            indexes[i + 1], indexes[hi] = indexes[hi], indexes[i + 1]
            return i + 1

        def quickselect(lo: int, hi: int, remaining_k: int) -> None:
            if hi <= lo:
                return
            pi = partition(lo, hi)
            left_size = pi - lo
            if left_size + 1 >= remaining_k:
                quickselect(lo, pi - 1, remaining_k)
            else:
                quickselect(lo, pi - 1, left_size)
                quickselect(pi + 1, hi, remaining_k - left_size - 1)

        quickselect(0, len(indexes) - 1, min(k, len(indexes)))
        return indexes

    def sem_topk(
        self,
        instruction: str,
        df: pd.DataFrame,
        k: int,
        cols: Optional[List[str]] = None,
        cadenza_config: Optional[CadenzaConfig] = None,
    ) -> Tuple[pd.DataFrame, dict]:
        """Select top-K rows by semantic ranking via pairwise LLM comparison.

        Args:
            instruction: Ranking criterion in natural language.
            df         : Input DataFrame.
            k          : Number of top rows to return.
            cols       : Columns to use for comparison context.

        Returns:
            (top_k_df, stats_dict)
        """
        config = cadenza_config or self.config
        model = config.common.direct_exec_model
        if model is None:
            model = config.logical.planning_model
        if model is None:
            raise ValueError("sem_topk requires at least one model configured")

        processing_cols = cols or list(df.columns)
        docs = _df_to_docs(df, processing_cols)

        n = len(docs)
        actual_k = min(k, n)

        if n <= 3:
            # Naive: all-pairs voting for very small N
            votes = [0] * n
            if n > 1:
                pairs = []
                pair_indices = []
                for i in range(n):
                    for j in range(i + 1, n):
                        pairs.append((docs[i], docs[j]))
                        pair_indices.append((i, j))
                comparisons = self._batch_pairwise_compare(pairs, instruction, model)
                for (i, j), is_first_better in zip(pair_indices, comparisons):
                    if is_first_better:
                        votes[i] += 1
                    else:
                        votes[j] += 1
            sorted_indices = sorted(range(n), key=lambda i: votes[i], reverse=True)
        else:
            sorted_indices = self._quicksort_topk(docs, instruction, actual_k, model)

        result_df = df.iloc[sorted_indices[:actual_k]].reset_index(drop=True)
        return result_df, {"direct_exec": True, "k": actual_k, "n": n}

    # ── Pipeline ──────────────────────────────────────────────────────────────

    def _run_pipeline(
        self,
        instruction: str,
        df: pd.DataFrame,
        table_schemas: Dict[str, List[str]],
        validation_data: Optional[pd.DataFrame],
        ground_truth_data: Optional[pd.DataFrame],
        config: CadenzaConfig,
    ) -> Tuple[pd.DataFrame, dict]:
        stats: Dict[str, Any] = {}

        # 1. Logical planning
        t0 = time.perf_counter()
        logical_plan = self.logical_planner.plan(instruction, table_schemas)
        stats["logical_planning"] = {"latency_sec": round(time.perf_counter() - t0, 4)}

        # 2. Rule enumeration
        candidates = self._enumerator.enumerate(logical_plan, table_schemas)

        # 3. Physical planning
        t0 = time.perf_counter()
        val_df = validation_data if validation_data is not None else pd.DataFrame()
        gt_df = ground_truth_data if ground_truth_data is not None else pd.DataFrame()
        physical_plan = self.physical_planner.plan(
            candidates=candidates,
            validation_data=val_df,
            ground_truth_data=gt_df,
            tables={_INPUT_TABLE: df},
        )
        stats["physical_planning"] = {"latency_sec": round(time.perf_counter() - t0, 4)}

        # 4. Execution
        t0 = time.perf_counter()
        tables = self._build_tables(physical_plan, df)
        exec_result = self.execution_engine.execute(
            physical_plan.plan,
            tables,
            router_fns=physical_plan.router_fns,
        )
        stats["execution"] = {"latency_sec": round(time.perf_counter() - t0, 4)}

        total = sum(v["latency_sec"] for v in stats.values())
        stats["summary"] = {"total_latency_sec": round(total, 4)}

        return exec_result.output, stats

    # ── Oracle validation synthesis ───────────────────────────────────────────

    def _synthesize_filter_validation_data(
        self,
        df: pd.DataFrame,
        instruction: str,
        cols: List[str],
        config: CadenzaConfig,
    ) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        oracle = config.common.oracle_model
        sample_size = config.common.sample_size or 0

        if oracle is None or sample_size <= 0:
            return None, None

        n = min(len(df), sample_size)
        if n == 0:
            return None, None

        sample_df = df.sample(n=n, random_state=42).copy()
        docs = _df_to_docs(sample_df, cols)

        prompts = [
            [Message(
                role="user",
                content=f"Instruction: {instruction}\n\nRow: {json.dumps(doc, ensure_ascii=False)}",
            )]
            for doc in docs
        ]

        try:
            result = oracle.generate(prompts)
            answers = ["true" in r.lower() for r in result.outputs]
            filtered_df = sample_df[[TRACK_ID_COL] + cols][answers].copy()
            return sample_df[[TRACK_ID_COL] + cols], filtered_df
        except Exception as e:
            logger.warning("[Orchestrator] Oracle filter synthesis failed: %s", e)
            return None, None

    def _synthesize_map_validation_data(
        self,
        df: pd.DataFrame,
        instruction: str,
        cols: List[str],
        config: CadenzaConfig,
    ) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        oracle = config.common.oracle_model
        sample_size = config.common.sample_size or 0

        if oracle is None or sample_size <= 0:
            return None, None

        n = min(len(df), sample_size)
        if n == 0:
            return None, None

        sample_df = df.sample(n=n, random_state=42).copy()
        docs = _df_to_docs(sample_df, cols)

        prompts = [
            [Message(
                role="user",
                content=f"Instruction: {instruction}\n\nRow: {json.dumps(doc, ensure_ascii=False)}",
            )]
            for doc in docs
        ]

        try:
            result = oracle.generate(prompts)
            gt_df = sample_df[[TRACK_ID_COL] + cols].copy()
            gt_df[_INTERNAL_MAP_COL] = result.outputs
            return sample_df[[TRACK_ID_COL] + cols], gt_df
        except Exception as e:
            logger.warning("[Orchestrator] Oracle map synthesis failed: %s", e)
            return None, None

    # ── Prompt builders ───────────────────────────────────────────────────────

    def _construct_fewshot_filter_prompt(
        self,
        base_instruction: str,
        pos_docs: List[Dict],
        neg_docs: List[Dict],
        max_chars: int = 12000,
    ) -> str:
        header = (
            "### Analytic Goal: Row Selection (Filtering)\n"
            "Select only rows satisfying the condition below.\n\n"
            f"Filtering Condition: {base_instruction}\n\n"
        )
        examples = ""
        used = len(header)

        for doc in pos_docs:
            blk = f"- Row: {doc}\n  -> Decision: PASS (True)\n\n"
            if used + len(blk) > max_chars:
                break
            examples += blk
            used += len(blk)

        for doc in neg_docs:
            blk = f"- Row: {doc}\n  -> Decision: DROP (False)\n\n"
            if used + len(blk) > max_chars:
                break
            examples += blk
            used += len(blk)

        if examples:
            header += "**Reference Examples:**\n" + examples

        return header

    def _construct_fewshot_map_prompt(
        self,
        base_instruction: str,
        docs: List[Dict],
        answers: List[Any],
        max_chars: int = 12000,
    ) -> str:
        header = (
            "### Analytic Goal: Column Generation (Map)\n"
            "Generate an output value for each row based on the rule below.\n\n"
            f"Transformation Rule: {base_instruction}\n"
        )

        if not docs or not answers or len(docs) != len(answers):
            return header

        examples = "\n**Reference Examples (Input -> Output):**\n"
        used = len(header) + len(examples)

        for doc, ans in zip(docs, answers):
            blk = f"- Input: {doc}\n  -> Output: {ans}\n\n"
            if used + len(blk) > max_chars:
                break
            examples += blk
            used += len(blk)

        return header + examples

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _build_tables(self, pp: PhysicalPlan, df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """Map input df to all SCAN table names referenced in the plan."""
        scan_tables = {n.table for n in pp.plan.nodes if n.op == "SCAN"}
        return {t: df for t in scan_tables}

    def _create_empty_result_schema(self, l1: pd.DataFrame, l2: pd.DataFrame) -> pd.DataFrame:
        l1_r = _apply_suffixes(l1, l2, "left")
        l2_r = _apply_suffixes(l2, l1, "right")
        return pd.concat([l1_r.head(0), l2_r.head(0)], axis=1)


# ── Module-level helpers ──────────────────────────────────────────────────────

def _df_to_docs(df: pd.DataFrame, cols: List[str]) -> List[Dict]:
    """Convert DataFrame rows to list of dicts (only specified columns)."""
    available = [c for c in cols if c in df.columns]
    return df[available].to_dict(orient="records")


def _df_to_text_list(df: pd.DataFrame, cols: List[str]) -> List[str]:
    """Convert DataFrame rows to list of text strings for aggregation."""
    available = [c for c in cols if c in df.columns]
    texts = []
    for _, row in df[available].iterrows():
        parts = [f"{c}: {row[c]}" for c in available]
        texts.append(", ".join(parts))
    return texts


def _apply_suffixes(target: pd.DataFrame, other: pd.DataFrame, side: str) -> pd.DataFrame:
    """Rename overlapping columns with :left or :right suffix."""
    overlap = set(target.columns) & set(other.columns)
    overlap -= {"_left_id", "_right_id"}
    if not overlap:
        return target.copy()
    return target.rename(columns={c: f"{c}:{side}" for c in overlap})
