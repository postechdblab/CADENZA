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
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import pandas as pd

from cadenza.adapters.caching import CachingLLMAdapter, InMemoryLLMCache
from cadenza.adapters.types import Message
from cadenza.catalog.catalog import CadenzaCatalog
from cadenza.common.report import (
    PipelineReport, LogicalPlanningRecord, SeedAttempt,
    RuleExplorationRecord, PhysicalCompilationEntry,
    OptimizationRecord, BOPlanRecord, BOTrialRecord,
    ExecutionRecord, NodeStatRecord, CascadeStageStats, SummaryRecord,
)
from cadenza.common.config import CadenzaConfig
from cadenza.common.constants import TRACK_ID_COL
from cadenza.common.logical import Plan
from cadenza.common.physical import PhysicalPlan
from cadenza.evaluator.evaluators import (
    EmptyGroundTruthPenaltyEvaluator,
    GenerationAccuracyEvaluator,
    GenerationTokenF1Evaluator,
    RetrievalF1Evaluator,
)
from cadenza.execution.engine import CadenzaEngine
from cadenza.planner.logical.enumerator import RuleEnumerator
from cadenza.planner.logical.logical_planner import LogicalPlanner
from cadenza.planner.physical.config import PhysicalConfig
from cadenza.planner.physical.physical_planner import PhysicalPlanner
from cadenza.resource.tasks import TextGeneration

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
        self._llm_cache = InMemoryLLMCache(max_entries=2048)

        # Wrap LLM adapters with request-level caching (matches original LOTUS behavior)
        self._wrap_models_with_cache()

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
            b_log=self.config.logical.b_log,
            b_ref=self.config.logical.b_ref,
        )

        # Prepare physical config defaults (router LM bridge)
        if self.config.physical.planning_lm is None and planning_model is not None:
            self.config.physical.planning_lm = _LMAdapterBridge(planning_model)

    def _wrap_models_with_cache(self) -> None:
        """Wrap all configured LLM adapters with request-level caching.

        The original LOTUS always had caching enabled by default. BO trials
        often repeat the same prompts (same data, different cascade params),
        so caching avoids redundant API calls and significantly speeds up
        optimization.
        """
        def _wrap(adapter):
            if adapter is None:
                return None
            if isinstance(adapter, CachingLLMAdapter):
                return adapter
            return CachingLLMAdapter(adapter, self._llm_cache)

        if self.config.common.oracle_model is not None:
            self.config.common.oracle_model = _wrap(self.config.common.oracle_model)

        # Also wrap LLM adapters inside ResourceManager's LLMAdapterResource
        # so BO trial cascade LLM calls (Stage 1) are cached across trials.
        if self.rm is not None and hasattr(self.rm, '_registry'):
            from cadenza.resource.bridges import LLMAdapterResource
            for resource in self.rm._registry.values():
                if isinstance(resource, LLMAdapterResource):
                    if not isinstance(resource._adapter, CachingLLMAdapter):
                        resource._adapter = _wrap(resource._adapter)

    # ── Default LLM accessor (replaces direct_exec_model) ─────────────────────

    def _get_default_lm(self) -> Optional[Any]:
        """Return the LLM adapter registered as TextGeneration.default in rm.

        This is the canonical "execution-tier default" LLM, used by:
          - Direct execution paths (sem_filter / sem_map / sem_extract / sem_agg / sem_topk)
          - Cascade general_purpose stages (via rm.get(TextGeneration.default))
        Returns None if rm is not configured or no default is registered.
        """
        if self.rm is None:
            return None
        try:
            from cadenza.resource.bridges import LLMAdapterResource
            resource = self.rm.get(TextGeneration.default)
            if isinstance(resource, LLMAdapterResource):
                return resource._adapter
        except KeyError:
            pass
        return None

    # ── Public API ────────────────────────────────────────────────────────────

    @staticmethod
    def is_optimization_available(
        df: pd.DataFrame,
        config: Optional[CadenzaConfig],
        df_2: Optional[pd.DataFrame] = None,
    ) -> bool:
        """Return False when direct execution is preferred (small data or no config).

        Threshold-only check: model availability is no longer part of the decision
        because the default execution model is owned by the ResourceManager, not
        CadenzaConfig.
        """
        if config is None:
            return False

        threshold = config.common.direct_exec_threshold
        if threshold <= 0:
            return True

        input_size = len(df) * len(df_2) if df_2 is not None else len(df)
        return input_size > threshold

    def _rank_rows_by_instruction_similarity(
        self,
        df: pd.DataFrame,
        instruction: str,
        cols: List[str],
    ) -> Optional[List[Any]]:
        """Order rows by similarity between the filter instruction and each row.

        Dispatches on modality:
          * Image column detected in ``cols`` → SigLIP image-text similarity
            (image pixels are the signal, not the filename). This is the
            right ranker for visual predicates like "sports shoes that are
            yellow and silver".
          * Otherwise → text embedding cosine on the row serialised with
            :func:`_format_row_text`.

        Returns a list of dataframe index labels, best-match first, or
        ``None`` when no suitable ranker resource is available. Plan-
        independent: the ranking uses only the original instruction +
        row modality, so BO plan comparisons stay fair.
        """
        if self.rm is None:
            logger.info("[scorer] skipped: no resource manager on orchestrator")
            return None

        import numpy as np

        # Detect image columns via dtype + sample values. Same heuristic as
        # _detect_modalities in the planner prompt — a column carries the
        # image modality when the pandas dtype advertises 'image' (e.g.
        # LOTUS ImageArray) OR every non-null sample resolves to an
        # existing file path, PIL.Image instance, or data URL.
        image_cols: List[str] = []
        for c in cols:
            if c not in df.columns:
                continue
            dtype_name = str(df[c].dtype).lower()
            if "image" in dtype_name:
                image_cols.append(c)
                continue
            sample = df[c].dropna()
            if sample.empty:
                continue
            n_check = min(len(sample), 5)
            hits = 0
            for v in sample.head(n_check):
                if hasattr(v, "save") and hasattr(v, "size"):  # PIL.Image
                    hits += 1
                elif isinstance(v, str) and (
                    v.startswith(("http://", "https://", "data:image"))
                    or (len(v) < 4096 and _is_image_path(v))
                ):
                    hits += 1
            if hits == n_check:
                image_cols.append(c)

        if image_cols:
            primary = image_cols[0]
            try:
                from cadenza.resource.tasks import ImageTextSimilarity
                try:
                    resource = self.rm.get(ImageTextSimilarity.default)
                except Exception as e:
                    logger.info(
                        "[scorer] image-text rank skipped: rm.get(ImageTextSimilarity) failed (%s)",
                        e,
                    )
                    return None
                inputs = [
                    {"image": img, "query": instruction}
                    for img in df[primary].tolist()
                ]
                outputs = resource.predict_batch(inputs)
                if len(outputs) != len(inputs):
                    logger.info(
                        "[scorer] image-text rank skipped: got %d outputs for %d inputs",
                        len(outputs), len(inputs),
                    )
                    return None
                scores = np.asarray(outputs["score"].tolist(), dtype=float)
                order = np.argsort(-scores)
                idx_labels = list(df.index)
                logger.info(
                    "[scorer] image-text rank: using column %r with SigLIP "
                    "(n=%d rows)", primary, len(scores),
                )
                return [idx_labels[i] for i in order]
            except Exception as e:
                import traceback
                logger.info(
                    "[scorer] image-text rank raised %s: %s\n%s",
                    type(e).__name__, e, traceback.format_exc(),
                )
                # Fall through to text-embedding path — might still give a
                # weak signal via filenames / captions in other columns.

        # Text embedding fallback (and default for non-image workloads).
        try:
            from cadenza.resource.bridges import EmbeddingAdapterResource
            from cadenza.resource.tasks import TextEmbedding
        except ImportError as e:
            logger.info("[scorer] skipped: embedding imports failed (%s)", e)
            return None
        try:
            resource = self.rm.get(TextEmbedding.default)
        except Exception as e:
            logger.info(
                "[scorer] skipped: rm.get(TextEmbedding.default) failed (%s)", e,
            )
            return None
        if not isinstance(resource, EmbeddingAdapterResource):
            logger.info(
                "[scorer] skipped: TextEmbedding resource is %s, not EmbeddingAdapterResource",
                type(resource).__name__,
            )
            return None

        try:
            row_texts: List[str] = []
            text_cols = [c for c in cols if c not in image_cols]
            if not text_cols:
                # Only image columns and image-text rank failed above.
                logger.info(
                    "[scorer] skipped: only image columns in cols and image-text rank unavailable"
                )
                return None
            for _, row in df[text_cols].iterrows():
                doc = row.to_dict()
                row_texts.append(_format_row_text(doc)[:1000])
            if not row_texts:
                logger.info("[scorer] skipped: no row texts to embed")
                return None

            inputs = [{"text": str(t)} for t in [instruction] + row_texts]
            outputs = resource.predict_batch(inputs)
            if len(outputs) != len(inputs):
                logger.info(
                    "[scorer] skipped: embedding batch returned %d outputs for %d inputs",
                    len(outputs), len(inputs),
                )
                return None
            emb_series = outputs["embedding"]
            instr_vec = np.asarray(emb_series.iloc[0], dtype=float)
            row_vecs = np.asarray(list(emb_series.iloc[1:]), dtype=float)
            if instr_vec.size == 0 or row_vecs.size == 0:
                logger.info(
                    "[scorer] skipped: empty embedding vectors (instr=%d, rows=%d)",
                    instr_vec.size, row_vecs.size,
                )
                return None
            denom = (
                np.linalg.norm(row_vecs, axis=1) * np.linalg.norm(instr_vec) + 1e-12
            )
            sims = row_vecs @ instr_vec / denom
            order = np.argsort(-sims)
            idx_labels = list(df.index)
            logger.info(
                "[scorer] text embedding rank: using cols %s (n=%d rows)",
                text_cols, len(sims),
            )
            return [idx_labels[i] for i in order]
        except Exception as e:
            import traceback
            logger.info(
                "[scorer] skipped: embedding batch raised %s: %s\n%s",
                type(e).__name__, e, traceback.format_exc(),
            )
            return None

    def _should_use_direct_exec(
        self,
        df: pd.DataFrame,
        config: CadenzaConfig,
    ) -> bool:
        """Return True when data is small enough to skip the optimization pipeline.

        Baseline backends (aflow / dyflow / coarse) must always run through
        their own dispatch — direct exec would silently route the call to
        cadenza's default LLM filter and the baseline would never execute.

        Audio-bearing DataFrames are only direct-exec safe when the active
        ``TextGeneration.default`` resource is an audio-capable LLM — the
        direct-exec path calls that model directly with the audio content.
        Callers signal this at the sem_*() callsite via ``oracle="audio"``
        (see ``_oracle_override_scope``), which temporarily swaps the
        default binding to ``audio-lm``. We check the current binding
        rather than hard-blocking audio to keep per-call control intact.
        """
        backend = getattr(config.common, "pipeline_backend", "cadenza")
        if backend in ("aflow", "dyflow", "coarse"):
            return False
        threshold = config.common.direct_exec_threshold
        if threshold <= 0:
            return False
        default_lm = self._get_default_lm()
        if default_lm is None:
            return False
        if self._df_has_audio_column(df):
            # Allow direct-exec only if the default LM advertises audio
            # support. Azure gpt-4.1 rejects input_audio (400), so we
            # continue to gate it out. When ``oracle="audio"`` is active
            # the default is swapped to ``audio-lm`` and this passes.
            model_id = str(getattr(default_lm, "model", "")).lower()
            audio_capable = "audio" in model_id
            if not audio_capable:
                return False
        return len(df) <= threshold

    @staticmethod
    def _df_has_audio_column(df: pd.DataFrame) -> bool:
        """Return True if any column's pandas dtype names audio.

        Matches the same heuristic used by ``plan_validator`` so operator
        routing and direct-exec gating stay in sync.
        """
        for col in getattr(df, "columns", []):
            dtype_name = str(df[col].dtype).lower()
            if "audio" in dtype_name:
                return True
        return False

    def _save_report(
        self,
        report: PipelineReport,
        operation_type: str,
        config: Optional[CadenzaConfig] = None,
    ) -> Optional[str]:
        """Save pipeline report to log_path if configured. Returns run_dir or None."""
        cfg = config or self.config
        log_path = cfg.common.log_path
        if not log_path:
            return None
        import os
        ts = time.strftime("%Y%m%d_%H%M%S")
        run_dir = os.path.join(log_path, f"{ts}_{operation_type}")
        os.makedirs(run_dir, exist_ok=True)
        report.save(os.path.join(run_dir, "pipeline_report.txt"), fmt="text")
        report.save(os.path.join(run_dir, "pipeline_report.json"), fmt="json")
        return run_dir

    def _direct_filter(
        self,
        instruction: str,
        df: pd.DataFrame,
        cols: List[str],
        model: Any,
    ) -> pd.DataFrame:
        """Run filter directly via LLM — no planning or optimization.

        Substitutes ``{col}`` placeholders in the instruction with row values
        (LOTUS-style) before sending to the model. For image columns, the
        placeholder is replaced inline with the actual image content so the
        LLM sees each image exactly where the instruction references it,
        with a per-image ``[Image: col]`` label so multi-image prompts (e.g.
        join cartesians) can align each image to its textual reference.
        """
        docs = _df_to_docs(df, cols)
        sys_instruction = (
            "You are a binary classifier. Read the user's question carefully "
            "and respond with exactly one word: True or False."
        )
        prompts = []
        for doc in docs:
            content = _build_direct_content(
                instruction, doc, cols, framing="claim"
            )
            prompts.append([
                Message(role="system", content=sys_instruction),
                Message(role="user", content=content),
            ])
        result = model.generate(prompts)
        keep = [_parse_filter_answer(r) for r in result.outputs]
        return df[keep].copy()

    def _direct_map(
        self,
        instruction: str,
        df: pd.DataFrame,
        cols: List[str],
        model: Any,
        suffix: str,
    ) -> pd.DataFrame:
        """Run map directly via LLM — no planning or optimization.

        Mirrors LOTUS ``map_formatter`` (zero-shot, non-CoT branch).
        """
        docs = _df_to_docs(df, cols)
        sys_instruction = (
            "You answer the user's instruction directly and concisely. "
            "Do not add explanations or commentary unless the instruction asks for them."
        )
        prompts = []
        for doc in docs:
            content = _build_direct_content(
                instruction, doc, cols, framing="instruction"
            )
            prompts.append([
                Message(role="system", content=sys_instruction),
                Message(role="user", content=content),
            ])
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
        seed_examples: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[pd.DataFrame, dict]:
        """Semantically filter rows of df that satisfy instruction.

        Args:
            seed_examples: Optional list of dicts that each identify a row
                in ``df`` via plain scalar columns (e.g. IDs or paths).
                Matched rows are guaranteed to appear in the oracle
                validation sample; the oracle still assigns the label.
                Primary use: sparse-positive workloads where random
                sampling rarely hits positives and BO loses F1 signal.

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
            if seed_examples:
                logger.warning(
                    "[Orchestrator] sem_filter received %d seed_examples "
                    "but is taking the direct_exec path — seeds are only "
                    "consumed by the oracle/BO pipeline and will be "
                    "ignored here.",
                    len(seed_examples),
                )
            direct_model = self._get_default_lm()
            t0 = time.perf_counter()
            filtered = self._direct_filter(instruction, df_tracked, processing_cols, direct_model)
            latency = time.perf_counter() - t0
            if TRACK_ID_COL not in df.columns:
                filtered = filtered.drop(columns=[TRACK_ID_COL], errors="ignore")
            report = PipelineReport("sem_filter", instruction, df)
            report.record_summary(SummaryRecord(
                total_latency_sec=latency, latency_breakdown={"execution": latency},
                output_rows=len(filtered), input_rows=len(df),
            ))
            run_dir = self._save_report(report, "filter", config)
            return filtered.reset_index(drop=True), {"direct_exec": True, "report": report, "run_dir": run_dir}

        processing_cols_with_id = processing_cols + [TRACK_ID_COL]

        # Initialize pipeline report
        report = PipelineReport("sem_filter", instruction, df)

        # Synthesize oracle validation data
        t_oracle = time.perf_counter()
        validation_data, ground_truth_data = self._synthesize_filter_validation_data(
            df=df_tracked,
            instruction=instruction,
            cols=processing_cols,
            config=config,
            seed_examples=seed_examples,
        )
        oracle_latency = time.perf_counter() - t_oracle

        if validation_data is not None and ground_truth_data is not None:
            oracle_model = config.common.oracle_model
            gt_ids = ground_truth_data[TRACK_ID_COL].tolist() if not ground_truth_data.empty else []
            report.record_oracle(
                model=getattr(oracle_model, "model", "unknown") if oracle_model else "none",
                sample_size=len(validation_data),
                total_rows=len(df),
                ground_truth_size=len(gt_ids),
                ground_truth_ids=gt_ids,
                latency_sec=oracle_latency,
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
        # LLM planner sees only user columns — TRACK_ID is a system column
        table_schemas = {_INPUT_TABLE: processing_cols}

        result_df, stats = self._run_pipeline(
            instruction=enriched_instruction,
            df=processing_df,
            table_schemas=table_schemas,
            validation_data=validation_data,
            ground_truth_data=ground_truth_data,
            config=config,
            report=report,
            operation_type="filter",
        )

        if result_df.empty:
            final_df = df.iloc[:0].copy()
        else:
            surviving_ids = set(result_df[TRACK_ID_COL].tolist())
            final_df = df_tracked[df_tracked[TRACK_ID_COL].isin(surviving_ids)].copy()
            if TRACK_ID_COL not in df.columns:
                final_df = final_df.drop(columns=[TRACK_ID_COL])
            final_df = final_df.reset_index(drop=True)

        # Record summary
        report.record_summary(SummaryRecord(
            total_latency_sec=stats.get("summary", {}).get("total_latency_sec", 0),
            latency_breakdown={k: v["latency_sec"] for k, v in stats.items() if isinstance(v, dict) and "latency_sec" in v},
            output_rows=len(final_df),
            input_rows=len(df),
        ))

        stats["report"] = report
        return final_df, stats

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
            direct_model = self._get_default_lm()
            t0 = time.perf_counter()
            result = self._direct_map(instruction, df_tracked, processing_cols, direct_model, suffix)
            latency = time.perf_counter() - t0
            if TRACK_ID_COL not in df.columns:
                result = result.drop(columns=[TRACK_ID_COL], errors="ignore")
            report = PipelineReport("sem_map", instruction, df)
            report.record_summary(SummaryRecord(
                total_latency_sec=latency, latency_breakdown={"execution": latency},
                output_rows=len(result), input_rows=len(df),
            ))
            run_dir = self._save_report(report, "map", config)
            return result.reset_index(drop=True), {"direct_exec": True, "report": report, "run_dir": run_dir}

        processing_cols_with_id = processing_cols + [TRACK_ID_COL]

        # Initialize pipeline report
        report = PipelineReport("sem_map", instruction, df)

        # Synthesize validation data
        t_oracle = time.perf_counter()
        validation_data, ground_truth_data = self._synthesize_map_validation_data(
            df=df_tracked,
            instruction=instruction,
            cols=processing_cols,
            config=config,
        )
        oracle_latency = time.perf_counter() - t_oracle

        if validation_data is not None and ground_truth_data is not None:
            oracle_model = config.common.oracle_model
            report.record_oracle(
                model=getattr(oracle_model, "model", "unknown") if oracle_model else "none",
                sample_size=len(validation_data),
                total_rows=len(df),
                ground_truth_size=len(ground_truth_data),
                latency_sec=oracle_latency,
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
        # LLM planner sees only user columns — TRACK_ID is a system column
        table_schemas = {_INPUT_TABLE: processing_cols}

        result_df, stats = self._run_pipeline(
            instruction=enriched_instruction,
            df=processing_df,
            table_schemas=table_schemas,
            validation_data=validation_data,
            ground_truth_data=ground_truth_data,
            config=config,
            report=report,
            operation_type="map",
        )

        final_df = df.copy()

        if result_df.empty:
            final_df[suffix] = None
        else:
            # Find target column: expect _INTERNAL_MAP_COL (instruction tells LLM to produce it)
            target_col = _INTERNAL_MAP_COL if _INTERNAL_MAP_COL in result_df.columns else None
            if target_col is None:
                # Fallback: first non-input, non-auxiliary column
                skip = set(processing_cols_with_id) | {
                    "score", "all_scores", "top_score", "response", "input",
                }
                candidates = [c for c in result_df.columns if c not in skip]
                target_col = candidates[0] if candidates else None

            if target_col:
                if TRACK_ID_COL in result_df.columns:
                    map_result = result_df[[TRACK_ID_COL, target_col]].rename(columns={target_col: suffix})
                    # Oracle-known rows: the plan skipped them, so plug in
                    # the oracle's answer from ``_INTERNAL_MAP_COL`` under
                    # the same ``suffix`` column so the caller sees a
                    # complete map output. Oracle rows are authoritative
                    # so they override any accidental plan output for the
                    # same TRACK_ID (drop_duplicates prefers the first =
                    # oracle).
                    if (
                        ground_truth_data is not None
                        and not ground_truth_data.empty
                        and TRACK_ID_COL in ground_truth_data.columns
                        and _INTERNAL_MAP_COL in ground_truth_data.columns
                    ):
                        oracle_map = (
                            ground_truth_data[[TRACK_ID_COL, _INTERNAL_MAP_COL]]
                            .rename(columns={_INTERNAL_MAP_COL: suffix})
                        )
                        map_result = pd.concat(
                            [oracle_map, map_result], ignore_index=True,
                        ).drop_duplicates(subset=TRACK_ID_COL, keep="first")
                    if TRACK_ID_COL not in final_df.columns:
                        final_df[TRACK_ID_COL] = final_df.index.tolist()
                    final_df = final_df.merge(map_result, on=TRACK_ID_COL, how="left")
                    if TRACK_ID_COL not in df.columns:
                        final_df = final_df.drop(columns=[TRACK_ID_COL])
                elif len(result_df) == len(final_df):
                    # Positional assignment when TRACK_ID_COL was dropped (e.g. by PROJECT)
                    final_df[suffix] = result_df[target_col].values
                else:
                    final_df[suffix] = None
            else:
                final_df[suffix] = None

        # Record summary
        report.record_summary(SummaryRecord(
            total_latency_sec=stats.get("summary", {}).get("total_latency_sec", 0),
            latency_breakdown={k: v["latency_sec"] for k, v in stats.items() if isinstance(v, dict) and "latency_sec" in v},
            output_rows=len(final_df),
            input_rows=len(df),
        ))

        stats["report"] = report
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

        # Rename with explicit left_/right_ prefix to avoid pandas _x/_y suffix
        # which confuses the LLM planner into thinking there are two tables.
        # Strip any ``:left`` / ``:right`` marker that flowed in from the
        # instruction template — the ``left_`` / ``right_`` prefix on the
        # cartesian column already disambiguates the side, and the marker just
        # clutters column names like ``left_productDisplayName:left`` which
        # derails the planner's column-ref reasoning. The FINAL sem_join output
        # still gets its ``:left`` / ``:right`` contract via ``_apply_suffixes``
        # below, so public callers see no difference.
        def _clean(proj: str) -> str:
            for marker in (":left", ":right"):
                if proj.endswith(marker):
                    return proj[: -len(marker)]
            return proj

        l1_rename = {orig: f"left_{_clean(proj)}" for orig, proj in left_on_map.items()}
        l2_rename = {orig: f"right_{_clean(proj)}" for orig, proj in right_on_map.items()}
        l1_proj = l1_full[real_left_cols + ["_left_id"]].rename(columns=l1_rename)
        l2_proj = l2_full[real_right_cols + ["_right_id"]].rename(columns=l2_rename)

        cartesian_df = pd.merge(l1_proj, l2_proj, how="cross")
        semantic_cols = [c for c in cartesian_df.columns if c not in {"_left_id", "_right_id"}]

        # Inject TRACK_ID_COL so sem_filter preserves original cartesian row indices.
        cartesian_semantic = cartesian_df[semantic_cols].copy()
        cartesian_semantic[TRACK_ID_COL] = cartesian_semantic.index.tolist()

        logger.info(
            "[sem_join] Cartesian: %d x %d = %d pairs, semantic_cols=%s",
            len(l1), len(l2), len(cartesian_df), semantic_cols,
        )

        # Rewrite instruction to use the renamed column references.
        # sem_join renames columns with left_/right_ prefix, but the original
        # instruction uses {original_col} placeholders. Without rewriting,
        # _direct_filter can't substitute values → LLM sees literal {col}
        # text → rejects everything.
        rewritten = instruction
        for orig_col, proj_col in left_on_map.items():
            clean = _clean(proj_col)
            # Handle both bare ``{orig_col}`` (instruction did not mark the
            # side) and explicitly marked ``{orig_col:left}`` forms.
            rewritten = rewritten.replace(
                "{" + proj_col + "}", "{left_" + clean + "}"
            )
            rewritten = rewritten.replace(
                "{" + orig_col + "}", "{left_" + clean + "}"
            )
        for orig_col, proj_col in right_on_map.items():
            clean = _clean(proj_col)
            rewritten = rewritten.replace(
                "{" + proj_col + "}", "{right_" + clean + "}"
            )
            rewritten = rewritten.replace(
                "{" + orig_col + "}", "{right_" + clean + "}"
            )

        col_desc = " and ".join(semantic_cols)

        # Fast path: small enough for direct_exec → build a structured
        # LEFT / RIGHT multimodal message that cleanly separates the two
        # records. This is much more accurate than splicing values into a
        # single blob, especially for multi-image pairs where the LLM needs
        # to align each image with the correct side of the join.
        if self._should_use_direct_exec(cartesian_semantic, config):
            direct_model = self._get_default_lm()
            t0 = time.perf_counter()
            filtered_result_df = self._direct_join(
                cartesian=cartesian_semantic,
                instruction=instruction,
                left_cols=list(l1_rename.values()),
                right_cols=list(l2_rename.values()),
                model=direct_model,
            )
            latency = time.perf_counter() - t0
            report = PipelineReport("sem_join", instruction, cartesian_df)
            report.record_summary(SummaryRecord(
                total_latency_sec=latency, latency_breakdown={"execution": latency},
                output_rows=len(filtered_result_df), input_rows=len(cartesian_df),
            ))
            run_dir = self._save_report(report, "join", config)
            # Populate "summary" so the post-merge overwrite below sees the
            # actual direct-exec latency instead of defaulting to zero.
            stats = {
                "direct_exec": True, "report": report, "run_dir": run_dir,
                "summary": {"total_latency_sec": latency},
                "execution": {"latency_sec": latency},
            }
        else:
            filter_instruction = (
                f"Each row contains a pair ({col_desc}). "
                f"Keep only rows where: {rewritten}"
            )
            filtered_result_df, stats = self.sem_filter(
                instruction=filter_instruction,
                df=cartesian_semantic,
                cols=semantic_cols,
                cadenza_config=config,
            )

        # Update report to reflect sem_join context
        report = stats.get("report")
        if report is not None:
            report.operation = "sem_join"
            report.instruction = instruction
            report.input_rows = len(cartesian_df)
            report.input_cols = semantic_cols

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

        # Overwrite summary with join-level info (sem_filter already logged its own)
        if report is not None:
            report.record_summary(SummaryRecord(
                total_latency_sec=stats.get("summary", {}).get("total_latency_sec", 0),
                latency_breakdown={k: v["latency_sec"] for k, v in stats.items() if isinstance(v, dict) and "latency_sec" in v},
                output_rows=len(final_df),
                input_rows=len(cartesian_df),
            ), silent=True)

        return final_df, stats

    def _direct_join(
        self,
        cartesian: pd.DataFrame,
        instruction: str,
        left_cols: List[str],
        right_cols: List[str],
        model: Any,
    ) -> pd.DataFrame:
        """Run a join directly via LLM — no planning or optimization.

        Sends each cartesian pair as a clearly structured LEFT / RIGHT
        message, interleaving text fields and image content on each side,
        then asks the model whether the pair satisfies the user's join
        condition. The LEFT/RIGHT scaffold is deliberately explicit so the
        model does not have to infer which image belongs to which record —
        the failure mode we observed on Q10 where two labelled images in a
        single blob were sometimes matched to the wrong text.
        """
        from cadenza.adapters.content_types import AudioContent, ImageContent, TextContent

        import re
        cleaned_instruction = re.sub(r"\{[^}]+\}", "", instruction).strip()
        cleaned_instruction = re.sub(r"\s{2,}", " ", cleaned_instruction)

        sys_instruction = (
            "You evaluate join conditions on pairs of records. You will be "
            "shown two data records (LEFT and RIGHT), each with text fields "
            "and possibly images or audio, followed by a join condition. "
            "Decide whether the condition holds for the LEFT–RIGHT pair. "
            "Answer with exactly one word: True or False."
        )

        # Cache ContentPart objects per media value so the same image/audio
        # file is encoded once even though it shows up on O(N×M) cartesian
        # pairs. `id(val)` keys the cache for non-hashable values (PIL
        # Image, bytes); plain paths and URLs key on their string.
        media_cache: Dict[Any, Any] = {}

        def _media_part(val: Any) -> Optional[Any]:
            key = val if isinstance(val, (str, int, float)) else id(val)
            if key in media_cache:
                return media_cache[key]
            part = _value_to_content_part(val)
            if part is not None:
                media_cache[key] = part
            return part

        def _build_side(label: str, cols: List[str], row: Any) -> List:
            parts: List = [TextContent(text=f"{label} RECORD:")]
            media_entries: List[Tuple[str, Any]] = []
            text_entries: List[Tuple[str, str]] = []
            for col in cols:
                val = row.get(col) if hasattr(row, "get") else row[col]
                display = col
                if display.startswith("left_"):
                    display = display[len("left_"):]
                elif display.startswith("right_"):
                    display = display[len("right_"):]
                part = _media_part(val)
                if part is not None:
                    media_entries.append((display, part))
                else:
                    text_entries.append((display, str(val)))
            if text_entries:
                body = ", ".join(f"{k}: {v}" for k, v in text_entries)
                parts.append(TextContent(text=body))
            for display, part in media_entries:
                kind = "audio" if isinstance(part, AudioContent) else "image"
                parts.append(TextContent(text=f"{label} {kind} ({display}):"))
                parts.append(part)
            return parts

        prompts = []
        for _, row in cartesian.iterrows():
            content: List = []
            content.extend(_build_side("LEFT", left_cols, row))
            content.extend(_build_side("RIGHT", right_cols, row))
            content.append(TextContent(
                text=(
                    f"JOIN CONDITION: {cleaned_instruction}\n"
                    "Does the LEFT record join with the RIGHT record under "
                    "this condition? Answer True or False."
                )
            ))
            prompts.append([
                Message(role="system", content=sys_instruction),
                Message(role="user", content=content),
            ])

        result = model.generate(prompts)
        keep = [_parse_filter_answer(r) for r in result.outputs]
        return cartesian[keep].copy()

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
        output_cols: Dict[str, Any],
        cadenza_config: Optional[CadenzaConfig] = None,
    ) -> Tuple[pd.DataFrame, dict]:
        """Extract structured fields from each row into new columns.

        Each field is decomposed into an independent pipeline (planning → BO →
        cascade).  Oracle synthesis runs sequentially per field to avoid API
        rate-limit issues, then the per-field pipelines run in parallel.

        Args:
            df         : Input DataFrame.
            input_cols : Columns to read from.
            output_cols: {field_name: spec} where spec is one of:
                         - list[str] : constrained domain (e.g. ["positive", "negative"])
                         - str       : free-form description (e.g. "one-sentence summary")
                         - None      : infer from field name

        Returns:
            (df_with_new_columns, stats_dict)
        """
        config = cadenza_config or self.config

        # Verify at least one model is available
        default_lm = self._get_default_lm()
        has_planning = config.logical.planning_model is not None
        if default_lm is None and not has_planning:
            raise ValueError("sem_extract requires at least one model configured "
                             "(rm TextGeneration.default or planning_model)")

        # Direct execution path
        if self._should_use_direct_exec(df, config):
            direct_model = default_lm or config.logical.planning_model
            # Convert list specs to slash-separated strings for direct LLM
            direct_cols = {
                k: "/".join(v) if isinstance(v, list) else v
                for k, v in output_cols.items()
            }
            t0 = time.perf_counter()
            result = self._direct_extract(df, input_cols, direct_cols, direct_model)
            latency = time.perf_counter() - t0
            report = PipelineReport("sem_extract", str(output_cols), df)
            report.record_summary(SummaryRecord(
                total_latency_sec=latency, latency_breakdown={"execution": latency},
                output_rows=len(result), input_rows=len(df),
            ))
            run_dir = self._save_report(report, "extract", config)
            return result.reset_index(drop=True), {"direct_exec": True, "report": report, "run_dir": run_dir}

        # ── Pipeline path ────────────────────────────────────────────────────

        df_tracked = df.copy()
        if TRACK_ID_COL not in df_tracked.columns:
            df_tracked[TRACK_ID_COL] = df_tracked.index.tolist()

        processing_cols = [c for c in input_cols if c != TRACK_ID_COL]
        processing_cols_with_id = processing_cols + [TRACK_ID_COL]
        processing_df = df_tracked[processing_cols_with_id]
        table_schemas = {_INPUT_TABLE: processing_cols}

        # Phase 1: Build per-field instruction + oracle (sequential)
        field_data: Dict[str, Dict[str, Any]] = {}
        for field_name, spec in output_cols.items():
            is_constrained = isinstance(spec, list)

            if is_constrained:
                labels = spec
                label_str = ", ".join(labels)
                instruction = (
                    f"Classify each row into exactly one of: {label_str}. "
                    f"Answer with only the label, nothing else."
                )
                evaluator = GenerationTokenF1Evaluator(target_col=_INTERNAL_MAP_COL)
            else:
                instruction = spec or f"extract {field_name}"
                evaluator = GenerationTokenF1Evaluator(target_col=_INTERNAL_MAP_COL)

            validation_data, ground_truth_data = self._synthesize_map_validation_data(
                df=df_tracked, instruction=instruction, cols=processing_cols, config=config,
            )

            # Few-shot enrichment
            fewshot_docs, fewshot_answers = [], []
            if ground_truth_data is not None and not ground_truth_data.empty:
                if _INTERNAL_MAP_COL in ground_truth_data.columns:
                    sample = ground_truth_data.sample(n=min(len(ground_truth_data), 3), random_state=42)
                    fewshot_docs = _df_to_docs(sample, processing_cols)
                    fewshot_answers = sample[_INTERNAL_MAP_COL].tolist()

            enriched = self._construct_fewshot_map_prompt(instruction, fewshot_docs, fewshot_answers)

            field_data[field_name] = {
                "instruction": enriched,
                "validation_data": validation_data,
                "ground_truth_data": ground_truth_data,
                "evaluator": evaluator,
            }

        # Phase 2: Per-field pipelines — parallel
        # Each _run_pipeline creates its own PhysicalPlanner (no shared state).
        from concurrent.futures import ThreadPoolExecutor, as_completed

        def _run_field_pipeline(field_name: str) -> Tuple[str, pd.DataFrame, dict]:
            fd = field_data[field_name]
            field_physical = PhysicalConfig(
                bo_n_trials=config.physical.bo_n_trials,
                optimize_for=config.physical.optimize_for,
                w_quality=config.physical.w_quality,
                w_cost=config.physical.w_cost,
                w_latency=config.physical.w_latency,
                router_strategy=config.physical.router_strategy,
                planning_lm=config.physical.planning_lm,
                max_workers=config.physical.max_workers,
                quality_evaluator=fd["evaluator"],
            )
            field_config = CadenzaConfig(
                common=config.common,
                logical=config.logical,
                physical=field_physical,
                execution=config.execution,
            )
            report = PipelineReport("sem_extract", field_name, df)
            result_df, field_stats = self._run_pipeline(
                instruction=fd["instruction"],
                df=processing_df,
                table_schemas=table_schemas,
                validation_data=fd["validation_data"],
                ground_truth_data=fd["ground_truth_data"],
                config=field_config,
                report=report,
                operation_type=f"extract_{field_name}",
            )
            return field_name, result_df, field_stats

        final_df = df.copy()
        if TRACK_ID_COL not in final_df.columns:
            final_df[TRACK_ID_COL] = final_df.index.tolist()
        all_stats: Dict[str, dict] = {}

        with ThreadPoolExecutor(max_workers=len(output_cols)) as pool:
            futures = {
                pool.submit(_run_field_pipeline, field): field
                for field in output_cols
            }
            for fut in as_completed(futures):
                field_name = futures[fut]
                try:
                    fname, result_df, field_stats = fut.result()
                    target_col = _INTERNAL_MAP_COL if _INTERNAL_MAP_COL in result_df.columns else None
                    if target_col is None:
                        skip = set(processing_cols_with_id) | {
                            "score", "all_scores", "top_score", "response", "input",
                        }
                        candidates = [c for c in result_df.columns if c not in skip]
                        target_col = candidates[0] if candidates else None

                    if target_col and TRACK_ID_COL in result_df.columns:
                        mapped = result_df[[TRACK_ID_COL, target_col]].rename(columns={target_col: fname})
                        final_df = final_df.merge(mapped, on=TRACK_ID_COL, how="left")
                    elif target_col and len(result_df) == len(final_df):
                        final_df[fname] = result_df[target_col].values
                    else:
                        final_df[fname] = None
                    all_stats[fname] = field_stats
                except Exception as e:
                    logger.warning("[sem_extract] Field %r failed: %s", field_name, e)
                    final_df[field_name] = None
                    all_stats[field_name] = {"error": str(e)}

        # ── Normalize: map operator output to user-specified labels ────────
        for field_name, spec in output_cols.items():
            if isinstance(spec, list) and field_name in final_df.columns:
                label_map = {l.strip().lower(): l for l in spec}
                final_df[field_name] = final_df[field_name].apply(
                    lambda v, lm=label_map: lm.get(str(v).strip().lower(), v)
                    if pd.notna(v) else v
                )

        if TRACK_ID_COL not in df.columns:
            final_df = final_df.drop(columns=[TRACK_ID_COL], errors="ignore")

        return final_df.reset_index(drop=True), {"fields": all_stats}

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

        Pipeline optimization is not supported for aggregation (ground-truth
        synthesis is equivalent to the task itself). Always uses direct LLM
        with tree-reduce.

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
        model = self._get_default_lm()
        if model is None:
            model = config.logical.planning_model
        if model is None:
            raise ValueError("sem_agg requires at least one model configured")
        logger.info("[sem_agg] Pipeline optimization unsupported; using direct LLM.")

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
        t0 = time.perf_counter()
        summary = self._direct_agg(instruction, docs, model)
        latency = time.perf_counter() - t0
        report = PipelineReport("sem_agg", instruction, df)
        report.record_summary(SummaryRecord(
            total_latency_sec=latency, latency_breakdown={"execution": latency},
            output_rows=1, input_rows=len(df),
        ))
        run_dir = self._save_report(report, "agg", config)
        return pd.DataFrame([{suffix: summary}]), {"direct_exec": True, "report": report, "run_dir": run_dir}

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

        Pipeline optimization is not supported for ranking (ranking criteria
        are inherently subjective and hard to evaluate automatically). Always
        uses direct LLM with pairwise comparison.

        Args:
            instruction: Ranking criterion in natural language.
            df         : Input DataFrame.
            k          : Number of top rows to return.
            cols       : Columns to use for comparison context.

        Returns:
            (top_k_df, stats_dict)
        """
        config = cadenza_config or self.config
        model = self._get_default_lm()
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
        report = PipelineReport("sem_topk", instruction, df)
        report.record_summary(SummaryRecord(
            total_latency_sec=0, latency_breakdown={},
            output_rows=len(result_df), input_rows=len(df),
        ))
        run_dir = self._save_report(report, "topk", config)
        return result_df, {"direct_exec": True, "k": actual_k, "n": n, "report": report, "run_dir": run_dir}

    # ── Pipeline ──────────────────────────────────────────────────────────────

    def _run_pipeline(
        self,
        instruction: str,
        df: pd.DataFrame,
        table_schemas: Dict[str, List[str]],
        validation_data: Optional[pd.DataFrame],
        ground_truth_data: Optional[pd.DataFrame],
        config: CadenzaConfig,
        report: Optional[PipelineReport] = None,
        operation_type: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, dict]:
        # Pipeline backend dispatch — swap CADENZA's logical+physical+exec
        # with an external baseline (AFlow / DyFlow). Same GT and column
        # projection apply, only the planner+executor changes.
        backend = getattr(config.common, "pipeline_backend", "cadenza")
        if backend in ("aflow", "dyflow", "coarse"):
            return self._run_baseline_pipeline(
                backend=backend,
                instruction=instruction,
                df=df,
                table_schemas=table_schemas,
                validation_data=validation_data,
                ground_truth_data=ground_truth_data,
                config=config,
                report=report,
                operation_type=operation_type,
            )

        stats: Dict[str, Any] = {}

        # 1. Logical planning (B_log independent synthesis attempts)
        t0 = time.perf_counter()
        # Extract small sample for data-aware planning (max 3 rows)
        _N_SAMPLE_ROWS = 3
        data_samples = {
            table: df.head(_N_SAMPLE_ROWS)
            for table, cols in table_schemas.items()
        } if not df.empty else None
        seed_plans = self.logical_planner.plan_candidates(
            instruction, table_schemas, data_samples=data_samples,
        )
        if not seed_plans:
            from cadenza.planner.logical.logical_planner import PlanningError
            raise PlanningError(
                f"Could not produce any valid plan after "
                f"{self.config.logical.b_log} synthesis attempts."
            )
        # Create run directory for logging if log_path configured
        run_dir = None
        if self.config.common.log_path:
            import os
            ts = time.strftime("%Y%m%d_%H%M%S")
            op_label = operation_type or "pipeline"
            run_dir = os.path.join(self.config.common.log_path, f"{ts}_{op_label}")
            os.makedirs(run_dir, exist_ok=True)

            from cadenza.execution.plan_io import dump_plan
            for i, seed in enumerate(seed_plans):
                dump_plan(
                    os.path.join(run_dir, f"seed_plan_{i}.json"),
                    seed,
                    instruction=instruction,
                    table_schemas=table_schemas,
                )

        logical_latency = round(time.perf_counter() - t0, 4)
        stats["logical_planning"] = {
            "latency_sec": logical_latency,
            "n_seeds": len(seed_plans),
        }

        if report is not None:
            lp_record = LogicalPlanningRecord(
                model=getattr(config.logical.planning_model, "model", "unknown"),
                b_log=config.logical.b_log,
                b_ref=config.logical.b_ref,
                n_produced=len(seed_plans),
                latency_sec=logical_latency,
            )
            for i, plan in enumerate(seed_plans):
                ops = " → ".join(
                    f"{n.op}({n.name})" if hasattr(n, "name") and n.op == "CATALOG" else n.op
                    for n in plan.nodes
                )
                catalog_params = {}
                for n in plan.nodes:
                    if n.op == "CATALOG" and n.params:
                        catalog_params = n.params
                lp_record.seeds.append(SeedAttempt(
                    seed_idx=i, phases=["draft → valid"],
                    final_plan_summary=ops, params=catalog_params, success=True,
                ))
            report.record_logical_planning(lp_record)

        # 2. Rule enumeration (expand each seed plan)
        candidates = []
        seed_candidate_counts = []
        for seed_idx, seed in enumerate(seed_plans):
            expanded = self._enumerator.enumerate(seed, table_schemas)
            seed_candidate_counts.append((seed_idx, len(expanded), []))
            candidates.extend(expanded)

        # 2b. Sample execution validation — crash-test each candidate on 2 rows.
        # Plans that crash are refined via planner feedback (not dropped).
        if candidates and not df.empty:
            _SAMPLE_N = min(2, len(df))
            sample_df = df.head(_SAMPLE_N).copy()
            valid_candidates = []
            for plan in candidates:
                scan_tables = {n.table for n in plan.nodes if n.op == "SCAN"}
                tables_map = {name: sample_df for name in scan_tables}
                try:
                    self.execution_engine.execute(plan, tables_map)
                    valid_candidates.append(plan)
                except Exception as e:
                    ops = " → ".join(
                        f"CATALOG({n.name})" if n.op == "CATALOG" and hasattr(n, "name") else n.op
                        for n in plan.nodes
                    )
                    logger.info(
                        "[SampleExec] Plan (%s) crashed: %s — attempting refine", ops, e,
                    )
                    # Try to refine the crashing plan
                    refined = self.logical_planner.refine_with_error(
                        plan, str(e), instruction, table_schemas,
                        data_samples=data_samples,
                    )
                    if refined is not None:
                        # Verify the refined plan also executes
                        try:
                            scan_tables_r = {n.table for n in refined.nodes if n.op == "SCAN"}
                            tables_map_r = {name: sample_df for name in scan_tables_r}
                            self.execution_engine.execute(refined, tables_map_r)
                            valid_candidates.append(refined)
                            ops_r = " → ".join(
                                f"CATALOG({n.name})" if n.op == "CATALOG" and hasattr(n, "name") else n.op
                                for n in refined.nodes
                            )
                            logger.info("[SampleExec] Refined → %s", ops_r)
                        except Exception as e2:
                            logger.info("[SampleExec] Refined plan also crashed: %s — dropping", e2)
                    else:
                        logger.info("[SampleExec] Refine failed — dropping plan")
            if valid_candidates:
                candidates = valid_candidates
            else:
                logger.warning(
                    "[SampleExec] All %d candidates crashed, keeping all for BO fallback.",
                    len(candidates),
                )

        if report is not None:
            report.record_rule_exploration(RuleExplorationRecord(
                seed_candidates=seed_candidate_counts,
                total_candidates=len(candidates),
            ))

        # 3. Physical planning — create per-call planner (fresh config, profiling, state)
        t0 = time.perf_counter()
        # Fallback: if oracle failed, use original df sample as validation data
        if validation_data is not None and not validation_data.empty:
            val_df = validation_data
        else:
            n = min(len(df), 20)
            val_df = df.head(n).copy() if n > 0 else pd.DataFrame()
        gt_df = ground_truth_data if ground_truth_data is not None else pd.DataFrame()

        # Build per-call physical config with all necessary fields
        phys_config = config.physical
        if phys_config.planning_lm is None and self.config.physical.planning_lm is not None:
            phys_config.planning_lm = self.config.physical.planning_lm
        if not hasattr(phys_config, "_direct_exec_model") or phys_config._direct_exec_model is None:
            phys_config._direct_exec_model = self._get_default_lm()
        planner = PhysicalPlanner(
            self.catalog,
            config=phys_config,
            engine=self.execution_engine,
            rm=self.rm,
        )
        planner.compiler.instruction = instruction
        planner.compiler.sample_df = df.head(3) if not df.empty else None

        physical_plan = planner.plan(
            candidates=candidates,
            validation_data=val_df,
            ground_truth_data=gt_df,
            tables={_INPUT_TABLE: df},
        )
        # Store for report access
        self._last_planner = planner

        phys_latency = round(time.perf_counter() - t0, 4)
        stats["physical_planning"] = {"latency_sec": phys_latency}

        if report is not None:
            self._record_compilation(report, planner)
            self._record_optimization(report, physical_plan, config, phys_latency, planner)

        # 4. Execution (with oracle-skip merge).
        #
        # Rows we already asked the oracle about have authoritative labels —
        # re-running them through the plan is wasted cost AND strictly
        # worse quality (plan can only match oracle at best). So for EVERY
        # operation type (filter / join / map / extract) we exclude labeled
        # rows from the plan's input buffer.
        #
        # Merging oracle answers into the final output, though, is op-
        # specific:
        #   * FILTER/JOIN: union the plan's surviving rows with the oracle-
        #     positive rows by TRACK_ID — done here, inline.
        #   * MAP/EXTRACT: the output column name is determined by the
        #     caller (``suffix`` / ``output_cols``) and the caller already
        #     has merge logic. We leave the plan output short by
        #     ``len(oracle_labeled_ids)`` rows and rely on the caller to
        #     fill those rows from ``ground_truth_data``.
        t0 = time.perf_counter()
        oracle_labeled_ids: Set[Any] = set()
        oracle_positive_ids: Set[Any] = set()
        op_lower = (operation_type or "").lower()
        filter_like = op_lower in {"filter", "join"}
        skip_supported = bool(op_lower) and (
            filter_like or op_lower == "map" or op_lower.startswith("extract")
        )
        # Opt-in only: oracle-skip is a proxy-trusting optimisation that
        # hurts F1 when oracle semantics diverge from benchmark gold
        # (e.g. ecomm Q2). Keep off by default; enable per-query via
        # ``config.common.oracle_skip_enabled`` where alignment is known.
        skip_enabled = bool(
            getattr(config.common, "oracle_skip_enabled", False)
        )
        if (
            skip_enabled
            and skip_supported
            and validation_data is not None
            and TRACK_ID_COL in validation_data.columns
        ):
            oracle_labeled_ids = set(
                validation_data[TRACK_ID_COL].tolist()
            )
            if (
                filter_like
                and ground_truth_data is not None
                and TRACK_ID_COL in ground_truth_data.columns
            ):
                oracle_positive_ids = set(
                    ground_truth_data[TRACK_ID_COL].tolist()
                )

        try:
            if oracle_labeled_ids and TRACK_ID_COL in df.columns:
                df_for_pipeline = df[~df[TRACK_ID_COL].isin(oracle_labeled_ids)].copy()
                logger.info(
                    "[Oracle-skip] Skipping %d oracle-labelled row(s) from "
                    "plan execution; merging %d oracle-positive(s) into "
                    "output afterwards.",
                    len(oracle_labeled_ids), len(oracle_positive_ids),
                )
            else:
                df_for_pipeline = df
            tables = self._build_tables(physical_plan, df_for_pipeline)
            exec_result = self.execution_engine.execute(
                physical_plan.plan,
                tables,
                router_fns=physical_plan.router_fns,
            )

            # Merge oracle-positive rows back into the plan output (filter /
            # join operations only). Oracle's label is authoritative, so
            # any oracle-true row must appear in the final result regardless
            # of plan decisions. Deduplicate by TRACK_ID in case the plan
            # already emitted a row we're about to add.
            if (
                filter_like
                and oracle_positive_ids
                and exec_result.output is not None
                and TRACK_ID_COL in getattr(exec_result.output, "columns", [])
                and TRACK_ID_COL in df.columns
            ):
                oracle_rows = df[df[TRACK_ID_COL].isin(oracle_positive_ids)]
                # Keep only columns that exist in the plan output to avoid
                # width mismatches.
                common_cols = [c for c in exec_result.output.columns if c in oracle_rows.columns]
                if common_cols:
                    oracle_rows_to_add = oracle_rows[common_cols]
                    existing_ids = set(exec_result.output[TRACK_ID_COL].tolist())
                    oracle_rows_to_add = oracle_rows_to_add[
                        ~oracle_rows_to_add[TRACK_ID_COL].isin(existing_ids)
                    ]
                    if not oracle_rows_to_add.empty:
                        # Empty-plan-output case: pandas concat with an
                        # empty ExtensionArray-backed column (LOTUS
                        # ImageArray) raises "cannot do a non-empty take
                        # from an empty axes". Replace instead of concat.
                        if len(exec_result.output) == 0:
                            exec_result.output = oracle_rows_to_add.copy()
                        else:
                            exec_result.output = pd.concat(
                                [exec_result.output, oracle_rows_to_add],
                                ignore_index=False,
                            )
                        logger.info(
                            "[Oracle-skip] Merged %d oracle-positive row(s) "
                            "into plan output.", len(oracle_rows_to_add),
                        )

            exec_latency = round(time.perf_counter() - t0, 4)
            stats["execution"] = {"latency_sec": exec_latency}

            if report is not None:
                self._record_execution(report, physical_plan, exec_result, df, exec_latency)
        except Exception:
            exec_latency = round(time.perf_counter() - t0, 4)
            stats["execution"] = {"latency_sec": exec_latency}
            # Save partial report before re-raising
            if run_dir and report is not None:
                import os
                total = sum(v.get("latency_sec", 0) for v in stats.values())
                report.record_summary(SummaryRecord(
                    total_latency_sec=total, latency_breakdown=stats,
                    output_rows=0, input_rows=len(df),
                ))
                report.save(os.path.join(run_dir, "pipeline_report.txt"), fmt="text")
                report.save(os.path.join(run_dir, "pipeline_report.json"), fmt="json")
            raise

        total = sum(v["latency_sec"] for v in stats.values())
        stats["summary"] = {"total_latency_sec": round(total, 4)}

        # Save report to run directory
        if run_dir and report is not None:
            import os
            report.save(os.path.join(run_dir, "pipeline_report.txt"), fmt="text")
            report.save(os.path.join(run_dir, "pipeline_report.json"), fmt="json")

        stats["run_dir"] = run_dir
        return exec_result.output, stats

    def _run_baseline_pipeline(
        self,
        backend: str,
        instruction: str,
        df: pd.DataFrame,
        table_schemas: Dict[str, List[str]],
        validation_data: Optional[pd.DataFrame],
        ground_truth_data: Optional[pd.DataFrame],
        config: CadenzaConfig,
        report: Optional[PipelineReport] = None,
        operation_type: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, dict]:
        """Run pipeline via an external baseline planner (AFlow / DyFlow).

        Same inputs as _run_pipeline — the baseline receives the same
        column-projected df and oracle GT, but replaces logical+physical
        planning with code synthesis.

        Input/output column inference:
            - filter / join: input_cols == output_cols (filter-like)
            - map: output_cols = input_cols + [_INTERNAL_MAP_COL]
        """
        stats: Dict[str, Any] = {}
        t0 = time.perf_counter()

        # Infer input/output cols from operation_type and table_schemas.
        # _run_pipeline is called with df already projected to processing_cols
        # plus TRACK_ID_COL (system column).
        user_cols = list(table_schemas.get(_INPUT_TABLE, []))
        if operation_type == "map":
            input_cols = user_cols
            output_cols = user_cols + [_INTERNAL_MAP_COL]
        else:
            # filter / join (sem_join is converted to sem_filter upstream)
            input_cols = user_cols
            output_cols = user_cols

        # Pass through df with TRACK_ID_COL preserved so output can be
        # mapped back to original rows.
        df_full = df

        # Use validation_data if provided; AFlow / DyFlow will use df_full
        # otherwise.
        df_val = validation_data if validation_data is not None and not validation_data.empty else df_full

        if backend == "aflow":
            from cadenza.baselines.aflow import run_aflow_pipeline
            result_df = run_aflow_pipeline(
                user_instruction=instruction,
                input_cols=input_cols,
                output_cols=output_cols,
                df=df_full,
                validation_data=df_val,
                ground_truth_data=ground_truth_data,
                config=config,
                resource_manager=self.rm,
            )
        elif backend == "dyflow":
            from cadenza.baselines.dyflow import run_dyflow_pipeline
            result_df = run_dyflow_pipeline(
                user_instruction=instruction,
                input_cols=input_cols,
                output_cols=output_cols,
                df=df_full,
                validation_data=df_val,
                ground_truth_data=ground_truth_data,
                config=config,
                resource_manager=self.rm,
            )
        elif backend == "coarse":
            from cadenza.baselines.coarse import run_coarse_pipeline
            result_df = run_coarse_pipeline(
                user_instruction=instruction,
                input_cols=input_cols,
                output_cols=output_cols,
                df=df_full,
                validation_data=df_val,
                ground_truth_data=ground_truth_data,
                config=config,
                resource_manager=self.rm,
            )
        else:
            raise ValueError(f"Unknown pipeline_backend: {backend}")

        # Ensure TRACK_ID_COL survives so upstream sem_filter / sem_map can
        # map results back to original rows.
        if TRACK_ID_COL not in result_df.columns and TRACK_ID_COL in df_full.columns:
            result_df = result_df.copy()
            if len(result_df) == len(df_full):
                # Same length: positional alignment.
                result_df[TRACK_ID_COL] = df_full[TRACK_ID_COL].values
            elif len(result_df) > 0 and result_df.index.isin(df_full.index).all():
                # Filter-like with preserved index (e.g. df[mask]): recover via index.
                result_df[TRACK_ID_COL] = df_full.loc[result_df.index, TRACK_ID_COL].values
            else:
                # Last resort: join on user input columns. Works when input
                # rows are unique; otherwise upstream will hit KeyError.
                join_cols = [c for c in input_cols if c in result_df.columns and c in df_full.columns]
                if join_cols:
                    id_lookup = (
                        df_full[join_cols + [TRACK_ID_COL]]
                        .drop_duplicates(subset=join_cols, keep="first")
                    )
                    result_df = result_df.merge(id_lookup, on=join_cols, how="left")

        latency = round(time.perf_counter() - t0, 4)
        stats["baseline"] = {"backend": backend, "latency_sec": latency}
        stats["summary"] = {"total_latency_sec": latency}

        if report is not None:
            report.record_summary(SummaryRecord(
                total_latency_sec=latency,
                latency_breakdown={f"{backend}_pipeline": latency},
                output_rows=len(result_df),
                input_rows=len(df),
            ))

        return result_df, stats

    # ── Sample-based semantic plan validation ────────────────────────────────

    # ── Oracle validation synthesis ───────────────────────────────────────────

    @staticmethod
    def _resolve_seed_indices(
        df: pd.DataFrame,
        seed_examples: Optional[List[Dict[str, Any]]],
    ) -> List[Any]:
        """Resolve user-supplied seed dicts to row indices in ``df``.

        Each seed is a dict of {col: value} pairs. All pairs must match a
        row (AND semantics). Matching uses plain equality — ExtensionArray
        columns (e.g. ImageArray) should not be used as match keys; use
        ID / path columns instead.
        """
        if not seed_examples:
            return []
        resolved: List[Any] = []
        for i, seed in enumerate(seed_examples):
            if not isinstance(seed, dict):
                raise TypeError(
                    f"seed_examples[{i}] must be a dict, got "
                    f"{type(seed).__name__}"
                )
            if not seed:
                raise ValueError(f"seed_examples[{i}] is empty")
            mask = pd.Series(True, index=df.index)
            for k, v in seed.items():
                if k not in df.columns:
                    raise ValueError(
                        f"seed_examples[{i}]: column '{k}' not in df"
                    )
                try:
                    mask &= (df[k] == v)
                except Exception as e:
                    raise ValueError(
                        f"seed_examples[{i}]: equality on column '{k}' "
                        f"failed (use plain scalar columns like IDs / "
                        f"paths, not ExtensionArray columns): {e}"
                    ) from e
            hits = df.index[mask].tolist()
            if not hits:
                raise ValueError(
                    f"seed_examples[{i}]: no row matched {seed}"
                )
            if len(hits) > 1:
                raise ValueError(
                    f"seed_examples[{i}]: {len(hits)} rows matched "
                    f"{seed} — add more keys so one row matches uniquely"
                )
            resolved.append(hits[0])
        return resolved

    def _synthesize_filter_validation_data(
        self,
        df: pd.DataFrame,
        instruction: str,
        cols: List[str],
        config: CadenzaConfig,
        seed_examples: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        # Coarse baseline never reads validation/ground_truth data, so calling
        # the oracle here is pure cost waste (and pollutes the metric with
        # spurious planning-LM tokens). aflow/dyflow keep using the oracle.
        if getattr(config.common, "pipeline_backend", "cadenza") == "coarse":
            return None, None

        oracle = config.common.oracle_model
        sample_size = config.common.sample_size or 0

        if oracle is None or sample_size <= 0:
            return None, None

        n = min(len(df), sample_size)
        if n == 0:
            return None, None

        # Strip column references ({col_name}) from the instruction before
        # sending to the oracle — the actual data is already provided via
        # multimodal message parts. Leaving literal "{images}" in the text
        # confuses the LLM.
        import re
        clean_instruction = re.sub(r"\{[^}]+\}", "", instruction).strip()
        clean_instruction = re.sub(r"\s{2,}", " ", clean_instruction)

        filter_prompt = (
            f"Instruction: {clean_instruction}\n\n"
            "The row data (including any images) is provided above. "
            "Does this row satisfy the instruction? "
            "Answer with exactly 'true' or 'false'."
        )

        def _make_prompt(doc):
            return [Message(
                role="user",
                content=_build_oracle_content(filter_prompt, doc),
            )]

        # Sample with replacement for failed rows — maintain target sample size.
        # Some rows may fail (e.g. Azure content filter on specific images).
        # Draw replacements from the remaining pool until we reach n successes.
        all_indices = list(df.index)
        rng = __import__("random").Random(42)

        # DEBUG HOOK (not for production): force-include rows with these
        # product ids as oracle positives, bypassing the oracle LLM call.
        # Used to isolate "is BO-signal the bottleneck?" from "is oracle
        # positive-discovery the bottleneck?". Env var format:
        #   ORACLE_FORCE_POSITIVE_IDS=3312,3462,10037,10102,41825
        import os as _os
        _force_ids_raw = _os.environ.get("ORACLE_FORCE_POSITIVE_IDS", "").strip()
        forced_positive_indices: list = []
        if _force_ids_raw and "id" in df.columns:
            try:
                forced_ids = {int(x) for x in _force_ids_raw.split(",") if x.strip()}
                forced_rows = df[df["id"].astype(int).isin(forced_ids)]
                forced_positive_indices = list(forced_rows.index)
                logger.info(
                    "[Oracle] DEBUG: forcing %d rows as positive (ids=%s)",
                    len(forced_positive_indices), sorted(forced_ids),
                )
            except Exception as e:
                logger.warning("[Oracle] DEBUG force-positive parse failed: %s", e)
                forced_positive_indices = []

        # Oracle sampling strategy (lazy / chunk-scored):
        #   1. Initial sample is UNIFORM RANDOM — zero embedding cost,
        #      representative of workload distribution. For dense-positive
        #      workloads (base rate ≳ 5%) this already hits the
        #      target_positives threshold in the adaptive loop below
        #      without any SigLIP / embedding work.
        #   2. If after labeling the random sample we still need more
        #      positives, only THEN we pay embedding cost, and only on a
        #      SUBSET (one chunk at a time) of the remaining pool, not the
        #      full workload. This is the key cost control: rare-positive
        #      workloads still get a scorer-ranked boost, but dense ones
        #      never trigger it and embedding cost is bounded by the
        #      expansion budget, not workload size.
        sample_indices = rng.sample(all_indices, n)
        logger.info("[Oracle] Initial sample: uniform random (n=%d).", n)
        # DEBUG: union forced positive indices into the sample, trimming
        # random ones to keep total size = n.
        if forced_positive_indices:
            missing = [i for i in forced_positive_indices if i not in set(sample_indices)]
            if missing:
                trim = min(len(missing), max(0, n - len(missing)))
                sample_indices = missing + sample_indices[: max(0, n - len(missing))]
                sample_indices = sample_indices[:n]
                logger.info(
                    "[Oracle] DEBUG: injected %d forced-positive rows into sample.",
                    len(missing),
                )

        # Inject user-supplied seed examples into the sample. Seeds are
        # resolved against df via dict-key equality on plain scalar
        # columns (IDs, paths). Oracle still labels them — seeds only
        # guarantee presence in the validation sample, not the label.
        seed_resolved_indices = self._resolve_seed_indices(df, seed_examples)
        if seed_resolved_indices:
            # Reject seed lists that would crowd out every random pick —
            # the sample needs negatives from the workload distribution
            # so BO can distinguish cascade regimes.
            if len(seed_resolved_indices) > n:
                raise ValueError(
                    f"seed_examples has {len(seed_resolved_indices)} "
                    f"rows but sample_size={n} — reduce seeds or raise "
                    f"common.sample_size so random picks still fit"
                )
            missing = [i for i in seed_resolved_indices if i not in set(sample_indices)]
            if missing:
                sample_indices = missing + sample_indices[: max(0, n - len(missing))]
                sample_indices = sample_indices[:n]
                logger.info(
                    "[Oracle] Injected %d user-supplied seed row(s) into sample.",
                    len(missing),
                )

        used_indices = set(sample_indices)
        remaining_pool = [i for i in all_indices if i not in used_indices]
        # Expansion pool starts in unbiased random order; the adaptive
        # loop below will score chunks (not the whole pool) with SigLIP
        # only if the initial random sample hit fewer positives than the
        # target. This avoids paying O(N) embedding cost on workloads
        # where random sampling already suffices.
        rng.shuffle(remaining_pool)

        sample_df = df.loc[sample_indices].copy()
        docs = _df_to_docs(sample_df, cols)
        prompts = [_make_prompt(doc) for doc in docs]

        try:
            raw_answers = _robust_oracle_generate(oracle, prompts)

            # Replace failed rows (None answers) with fresh samples
            max_replacements = min(len(remaining_pool), n)
            replaced = 0
            for i, ans in enumerate(raw_answers):
                if ans is None and replaced < max_replacements:
                    # Draw replacement
                    new_idx = remaining_pool[replaced]
                    replaced += 1
                    new_row = df.loc[[new_idx]]
                    new_doc = _df_to_docs(new_row, cols)[0]
                    try:
                        result = oracle.generate([_make_prompt(new_doc)])
                        raw_answers[i] = _parse_filter_answer(result.outputs[0])
                        sample_df.iloc[i] = df.loc[new_idx]
                    except Exception:
                        raw_answers[i] = False  # ultimate fallback
                elif ans is None:
                    raw_answers[i] = False

            if replaced > 0:
                logger.info("[Oracle] Replaced %d failed samples with fresh ones", replaced)

            answers = [bool(a) for a in raw_answers]

            # DEBUG: override oracle answers for rows in forced_positive_indices.
            if forced_positive_indices:
                forced_set = set(forced_positive_indices)
                # sample_df index aligns positionally with answers.
                forced_overridden = 0
                for pos, idx in enumerate(sample_df.index):
                    if idx in forced_set and not answers[pos]:
                        answers[pos] = True
                        forced_overridden += 1
                if forced_overridden:
                    logger.info(
                        "[Oracle] DEBUG: overrode %d oracle answers to True (forced positives).",
                        forced_overridden,
                    )

            # Adaptive expansion: iteratively label scorer-ranked rows
            # until the sample holds at least ``target_positives`` positives
            # OR the total oracle-labelled row count hits ``max_samples``.
            # Rare-positive workloads (e.g. sf=5000 Q2 ~0.1% base rate)
            # otherwise give BO only 0–1 positives in a 50-sample, which
            # collapses F1 resolution to {0, 0.5, 1.0} and BO cannot
            # discriminate threshold regions. The cap guards against
            # workloads where positives are genuinely scarce or non-
            # existent — we cannot conjure positives that don't exist,
            # so spending an unbounded budget is wasted cost.
            target_positives = max(
                1, int(getattr(config.common, "oracle_target_positives", 5))
            )
            max_samples = max(
                n, int(getattr(config.common, "oracle_max_samples", 150))
            )
            early_stop_positives = max(
                1, int(getattr(config.common, "oracle_early_stop_positives", 3))
            )
            retry_max = max(
                0, int(getattr(config.common, "oracle_retry_max_attempts", 2))
            )
            retry_pool_size = max(
                1, int(getattr(config.common, "oracle_retry_pool_size", 500))
            )
            retry_label_budget = max(
                1, int(getattr(config.common, "oracle_retry_label_budget", 50))
            )
            current_positives = sum(answers)
            use_scorer = getattr(config.common, "scorer_guided_oracle", True)
            # Fixed-retry expansion: up to ``retry_max`` big-shot rounds.
            # Each round:
            #   1. Take ``retry_pool_size`` random rows from the still-
            #      unlabeled pool.
            #   2. SigLIP-rank them.
            #   3. Send the top ``retry_label_budget`` to the oracle.
            # Already-labeled rows are never re-scored or re-labelled.
            # Stops early when ``target_positives`` or ``max_samples`` is
            # reached.
            if current_positives >= early_stop_positives:
                logger.info(
                    "[Oracle] Early-stop: initial random sample has %d "
                    "positive(s) >= threshold %d — skipping expansion.",
                    current_positives, early_stop_positives,
                )
            elif (
                current_positives < target_positives
                and len(sample_df) < max_samples
                and remaining_pool
            ):
                logger.info(
                    "[Oracle] Fixed-retry expansion: %d positive(s) in "
                    "initial sample of %d, target=%d, retries≤%d, "
                    "pool=%d, labels/retry=%d, budget cap=%d.",
                    current_positives, len(sample_df), target_positives,
                    retry_max, retry_pool_size, retry_label_budget,
                    max_samples,
                )
                pool_cursor = 0
                total_drawn = 0
                for attempt in range(retry_max):
                    if (
                        current_positives >= target_positives
                        or len(sample_df) >= max_samples
                        or pool_cursor >= len(remaining_pool)
                    ):
                        break
                    room = max_samples - len(sample_df)
                    # Candidate pool for scoring (random slice; pool is
                    # already shuffled so this is an unbiased subsample).
                    pool_take = min(
                        retry_pool_size, len(remaining_pool) - pool_cursor,
                    )
                    candidates = remaining_pool[pool_cursor : pool_cursor + pool_take]
                    pool_cursor += len(candidates)
                    if not candidates:
                        break

                    # Rank candidates with SigLIP (if available); else keep
                    # them in random order.
                    scored_order = candidates
                    if use_scorer:
                        cand_df = df.loc[candidates]
                        ranking = self._rank_rows_by_instruction_similarity(
                            cand_df, clean_instruction, cols,
                        )
                        if ranking is not None and len(ranking) == len(candidates):
                            scored_order = list(ranking)

                    # Take top-K for oracle labelling. Budget-cap aware.
                    k = min(retry_label_budget, room)
                    if k <= 0:
                        break
                    labels_idxs = scored_order[:k]
                    total_drawn += len(labels_idxs)

                    batch_df = df.loc[labels_idxs].copy()
                    batch_docs = _df_to_docs(batch_df, cols)
                    batch_prompts = [_make_prompt(d) for d in batch_docs]
                    try:
                        batch_ans = _robust_oracle_generate(oracle, batch_prompts)
                    except Exception:
                        batch_ans = [None] * len(batch_prompts)
                    batch_bool = [bool(a) if a is not None else False for a in batch_ans]
                    sample_df = pd.concat([sample_df, batch_df], ignore_index=False)
                    answers.extend(batch_bool)
                    current_positives = sum(answers)
                    logger.info(
                        "[Oracle] Retry %d/%d: +%d labels (total=%d), "
                        "positives=%d/%d.",
                        attempt + 1, retry_max, len(labels_idxs),
                        len(sample_df), current_positives, target_positives,
                    )

                if current_positives >= target_positives:
                    logger.info(
                        "[Oracle] Fixed-retry expansion: target met "
                        "(positives=%d) after %d extra rows (total=%d).",
                        current_positives, total_drawn, len(sample_df),
                    )
                else:
                    logger.info(
                        "[Oracle] Fixed-retry expansion: exhausted retries — "
                        "positives=%d/%d after %d extra rows (total=%d).",
                        current_positives, target_positives,
                        total_drawn, len(sample_df),
                    )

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
        # See _synthesize_filter_validation_data: coarse ignores oracle data.
        if getattr(config.common, "pipeline_backend", "cadenza") == "coarse":
            return None, None

        oracle = config.common.oracle_model
        sample_size = config.common.sample_size or 0

        if oracle is None or sample_size <= 0:
            return None, None

        n = min(len(df), sample_size)
        if n == 0:
            return None, None

        sample_df = df.sample(n=n, random_state=42).copy()
        docs = _df_to_docs(sample_df, cols)

        map_instruction = (
            f"{instruction}\n\n"
            "Apply the instruction to this row. "
            "Output only the result value, nothing else."
        )
        prompts = [
            [Message(
                role="user",
                content=_build_oracle_content(map_instruction, doc),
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
            f"Transformation Rule: {base_instruction}\n\n"
            f"OUTPUT CONSTRAINT: The plan's final output MUST include a column named "
            f"'{_INTERNAL_MAP_COL}' containing the result for each row. "
            f"If the CATALOG operator produces a different column name, "
            f"add a MAP node to rename it: "
            f'adds: {{"{_INTERNAL_MAP_COL}": "<operator_output_column>"}}\n'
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

    def _record_compilation(self, report: PipelineReport, planner: Optional[PhysicalPlanner] = None) -> None:
        """Populate the compilation section of the report from physical planner results."""
        _planner = planner or getattr(self, "_last_planner", self.physical_planner)
        plan_results = getattr(_planner, "last_plan_results", [])
        entries: List[PhysicalCompilationEntry] = []

        for i, result in enumerate(plan_results):
            pp = result.get("plan")
            if pp is None:
                continue

            # Find CATALOG node info
            op_name = ""
            param_space: Dict[str, str] = {}
            for n in pp.plan.nodes:
                if n.op == "CATALOG" and hasattr(n, "name"):
                    op_name = n.name
                    for pname, tspec in n.tune.items():
                        rng = getattr(tspec, "range", None)
                        ptype = getattr(tspec, "param_type", "float")
                        if rng:
                            param_space[pname] = f"{ptype.capitalize()}[{rng[0]},{rng[1]}]"
                        else:
                            param_space[pname] = ptype
                    break

            # Router strategy
            router_strategy = getattr(
                _planner.compiler.config, "router_strategy", ""
            )

            # Stages from the physical operator
            stages: List[str] = []
            phys_op = self.catalog.get_operator(op_name) if op_name else None
            if phys_op is not None:
                for s in phys_op.stages:
                    role = getattr(s, "role", type(s).__name__)
                    stages.append(f"{type(s).__name__}({role})")

            entries.append(PhysicalCompilationEntry(
                plan_idx=i,
                operator_name=op_name,
                param_space=param_space,
                router_strategy=router_strategy,
                stages=stages,
            ))

        if entries:
            report.record_compilation(entries)

    def _record_optimization(
        self,
        report: PipelineReport,
        physical_plan: PhysicalPlan,
        config: CadenzaConfig,
        latency: float,
        planner: Optional[PhysicalPlanner] = None,
    ) -> None:
        """Populate optimization section of the report from optimizer history."""
        _planner = planner or getattr(self, "_last_planner", self.physical_planner)
        plan_results = getattr(_planner, "last_plan_results", [])
        best_idx = getattr(_planner, "last_best_idx", 0)

        bo_plans: List[BOPlanRecord] = []
        for i, result in enumerate(plan_results):
            history = result.get("history", [])
            # Find the operator name for this plan
            plan_obj = result.get("plan")
            op_name = ""
            if plan_obj:
                for n in plan_obj.plan.nodes:
                    if n.op == "CATALOG" and hasattr(n, "name"):
                        op_name = n.name
                        break

            trials = []
            for h in history:
                metrics = h.get("metrics", {})
                params_nested = h.get("params", {})
                # Flatten nested params {node_id: {param: val}} → {param: val}
                flat_params = {}
                for nid_params in params_nested.values():
                    if isinstance(nid_params, dict):
                        flat_params.update(nid_params)

                trials.append(BOTrialRecord(
                    trial_id=h.get("trial_id", 0),
                    params=flat_params,
                    quality=metrics.get("quality", 0),
                    cost=metrics.get("cost", 0),
                    latency=metrics.get("latency", 0),
                    llm_calls=int(metrics.get("llm_calls", 0)),
                    llm_ratio=float(metrics.get("llm_ratio", 0)),
                    score=h.get("score", 0),
                    selected=(h.get("trial_id") == result.get("selected_trial_id")),
                ))

            best_metrics = result.get("metrics", {})
            bo_plans.append(BOPlanRecord(
                plan_idx=i,
                operator_name=op_name,
                trials=trials,
                best_trial_id=result.get("selected_trial_id", -1),
                best_quality=best_metrics.get("quality", 0),
                best_score=result.get("score", 0),
            ))

        winner_score = plan_results[best_idx].get("score", 0) if plan_results else 0

        opt_record = OptimizationRecord(
            baseline_cost=getattr(_planner.optimizer, "max_cost", 0),
            baseline_latency=getattr(_planner.optimizer, "max_latency", 0),
            objective=config.physical.objective_term,
            weights={
                "quality": config.physical.effective_weights()[0],
                "cost": config.physical.effective_weights()[1],
                "latency": config.physical.effective_weights()[2],
            },
            plans=bo_plans,
            winner_idx=best_idx,
            winner_score=winner_score,
            total_latency_sec=latency,
        )
        report.record_optimization(opt_record)

    def _record_execution(
        self,
        report: PipelineReport,
        physical_plan: PhysicalPlan,
        exec_result: Any,
        input_df: pd.DataFrame,
        latency: float,
    ) -> None:
        """Populate execution section of the report."""
        plan_summary = " → ".join(
            f"{n.op}({n.name})" if hasattr(n, "name") and n.op == "CATALOG" else n.op
            for n in physical_plan.plan.nodes
        )

        # Collect per-node execution stats
        node_stats = []
        for ns in exec_result.stats:
            node_label = ns.op
            for n in physical_plan.plan.nodes:
                if n.id == ns.node_id and n.op == "CATALOG" and hasattr(n, "name"):
                    node_label = f"CATALOG({n.name})"
                    break
            node_stats.append(NodeStatRecord(
                node_id=ns.node_id, node_label=node_label,
                rows_in=ns.rows_in, rows_out=ns.rows_out, wall_sec=ns.wall_sec,
            ))

        # Collect cascade stats from execution result
        cascade_stages = []
        total_llm_calls = 0
        for node_id, stage_list in getattr(exec_result, "cascade_stats", {}).items():
            for cs in stage_list:
                stage = CascadeStageStats(
                    stage_idx=cs["stage_idx"],
                    stage_role=cs["role"],
                    rows_in=cs["rows_in"],
                    rows_accepted=cs["accepted"],
                    rows_cascaded=cs["cascaded"],
                )
                cascade_stages.append(stage)
                if cs["role"] == "general_purpose":
                    total_llm_calls += cs["rows_in"]

        # Collect tuned params (only CATALOG nodes have tune)
        params = {}
        for node in physical_plan.plan.nodes:
            if node.op == "CATALOG" and hasattr(node, "tune") and node.tune:
                for k, v in node.tune.items():
                    params[k] = v.effective()

        output_df = exec_result.output
        output_ids = output_df[TRACK_ID_COL].tolist() if TRACK_ID_COL in output_df.columns else []

        # record_execution logs automatically via PipelineReport
        report.record_execution(ExecutionRecord(
            plan_summary=plan_summary,
            params=params,
            node_stats=node_stats,
            cascade_stages=cascade_stages,
            total_llm_calls=total_llm_calls,
            total_rows=len(input_df),
            filter_in=len(input_df),
            filter_out=len(output_df),
            output_ids=output_ids,
            latency_sec=latency,
        ))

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


def _format_row_text(doc: Dict) -> str:
    """Format a single row as ``key: value`` lines.

    Matches LOTUS ``df2text`` DEFAULT serialization so that direct-exec
    prompts are byte-equivalent to ``lotus.sem_filter`` / ``sem_map``
    contexts (sans the few-shot examples and CoT scaffolding).
    """
    return "\n".join(f"{k}: {v}" for k, v in doc.items())


def _is_permanent_oracle_error(e: Exception) -> bool:
    """Heuristic for errors that won't succeed on retry.

    Azure's vision endpoint rejects some camera-trap / NSFW-similar
    images with ``"The model was unable to complete inference due to
    an internal error."`` — this is a **content-filter surrogate**,
    not a transient outage, so the same image will be rejected on
    every retry. Also covers explicit content-filter and invalid-image
    codes. Treating these as permanent lets the caller skip the
    ``max_retries`` loop and drop straight into per-row fallback or
    sample replacement, saving ~12s of wasted waits per bad chunk.
    """
    s = (str(e) or "").lower()
    permanent_markers = (
        "unable to complete inference",
        "content_filter",
        "content policy",
        "contentpolicyviolation",
        "responsibleai",
        "responsible ai",
        "invalid_image",
        "invalid image",
        "image_parse_error",
    )
    return any(m in s for m in permanent_markers)


def _robust_oracle_generate(
    oracle, prompts: list, *, chunk_size: int = 10, max_retries: int = 2,
) -> list[bool]:
    """Run oracle generate with per-chunk error isolation and retry.

    Splits prompts into chunks so a single bad input (e.g. an image that
    triggers Azure content filter) doesn't kill the entire oracle call.
    Failed chunks are retried, then individual rows are retried. Rows that
    still fail are marked None (handled by caller).

    Permanent errors (content filter, invalid image) skip the retry loop
    — retrying the same image against the same model is pure wall-clock
    waste, so we go straight to per-row fallback where only the bad
    item(s) are identified (good rows in the chunk still succeed).
    """
    answers: list[bool | None] = [None] * len(prompts)

    for start in range(0, len(prompts), chunk_size):
        chunk = prompts[start : start + chunk_size]
        chunk_answers = None

        for attempt in range(max_retries + 1):
            try:
                result = oracle.generate(chunk)
                chunk_answers = [_parse_filter_answer(r) for r in result.outputs]
                break
            except Exception as e:
                permanent = _is_permanent_oracle_error(e)
                logger.warning(
                    "[Oracle] Chunk %d-%d failed (attempt %d/%d)%s: %s",
                    start, start + len(chunk), attempt + 1, max_retries + 1,
                    " (permanent)" if permanent else "", e,
                )
                if permanent:
                    break  # no point retrying a content-filter / bad-image reject
                if attempt < max_retries:
                    import time as _time
                    _time.sleep(2 ** attempt)

        if chunk_answers is None:
            logger.warning("[Oracle] Per-row fallback for chunk %d-%d", start, start + len(chunk))
            chunk_answers = []
            for p in chunk:
                row_ans = None
                for attempt in range(max_retries + 1):
                    try:
                        result = oracle.generate([p])
                        row_ans = _parse_filter_answer(result.outputs[0])
                        break
                    except Exception as e:
                        if _is_permanent_oracle_error(e):
                            break  # this specific row is permanently bad
                        if attempt < max_retries:
                            import time as _time
                            _time.sleep(1)
                chunk_answers.append(row_ans)

        for i, ans in enumerate(chunk_answers):
            answers[start + i] = ans

    return answers


def _stratified_from_ranking(
    ranking: List[Any], n: int, rng: Any,
) -> List[Any]:
    """Pick ``n`` items from a similarity-ranked list in three strata.

    ``ranking`` is ordered best-first. We draw roughly n/2 from the top
    third (high similarity → likely positives), n/4 from the middle
    third (borderline), and n/4 from the bottom third (clear
    negatives). This keeps the oracle sample informative in both
    directions while still biasing toward rows worth checking. Within
    each stratum we draw uniformly at random via ``rng`` so two
    different BO rounds using the same scorer + seed get the same
    sample (determinism).
    """
    if n <= 0 or not ranking:
        return []
    if n >= len(ranking):
        return list(ranking)
    total = len(ranking)
    split1 = total // 3
    split2 = 2 * total // 3
    top = ranking[:max(split1, 1)]
    mid = ranking[split1:max(split2, split1 + 1)] or top
    bot = ranking[split2:] or mid

    n_top = n // 2
    n_mid = n // 4
    n_bot = n - n_top - n_mid  # remaining — at least floor(n/4)

    def _pick(pool: List[Any], k: int) -> List[Any]:
        if k <= 0 or not pool:
            return []
        return rng.sample(pool, min(k, len(pool)))

    picked = _pick(top, n_top) + _pick(mid, n_mid) + _pick(bot, n_bot)
    # Deduplicate while preserving order (strata can overlap when a
    # total-size < 3·stratum ratio falls through the or-fallbacks).
    seen: set = set()
    uniq: List[Any] = []
    for x in picked:
        if x in seen:
            continue
        seen.add(x)
        uniq.append(x)
    # Top up if dedup shrank us below n.
    if len(uniq) < n:
        leftover = [x for x in ranking if x not in seen]
        rng.shuffle(leftover)
        uniq.extend(leftover[: n - len(uniq)])
    return uniq[:n]


def _parse_filter_answer(output: str) -> bool:
    """Parse a filter response into a boolean.

    Accepts 'true', 'True', 'answer: true', etc. Rejects anything that
    doesn't START with 'true' after stripping — prevents false positives
    from responses like "not true" or "the instruction is not truly met".
    """
    if not output:
        return False
    text = output.strip().lower()
    if text.startswith("answer:"):
        text = text[len("answer:"):].strip()
    # Only accept if the first token is exactly "true" (with optional punctuation)
    first_token = text.split()[0].rstrip(".,;:!") if text.split() else ""
    return first_token == "true"


def _is_pil_image(value: object) -> bool:
    """Check if a value is a PIL Image without importing PIL at module level."""
    return hasattr(value, "size") and hasattr(value, "mode") and hasattr(value, "tobytes")


def _is_image_path(value: object) -> bool:
    """Check if a value is a file path that actually points to an image.

    Extension alone is not enough — a bare string like ``"6310.jpg"`` may well
    be an opaque product id that happens to carry an image suffix. We also
    require that the path resolves to an existing regular file so downstream
    code that treats this as an image can actually open it.
    """
    if not isinstance(value, str):
        return False
    if not value.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".webp")):
        return False
    try:
        import os
        return os.path.isfile(value)
    except (OSError, ValueError):
        return False


def _load_image_from_path(path: str, max_size: int = 512) -> object:
    """Load a PIL Image from a file path, resized for LLM context efficiency.

    Large product images (e.g. 2400×1600) base64-encode to ~30k tokens each.
    With 50 samples that exceeds any model's context window. Resizing to
    max_size keeps quality sufficient for classification while reducing tokens
    to ~2-4k per image.
    """
    try:
        from PIL import Image
        import os
        if os.path.isfile(path):
            img = Image.open(path).convert("RGB")
            img.thumbnail((max_size, max_size))
            return img
    except Exception:
        pass
    return None


def _pil_to_base64_url(img: object, max_size: int = 512) -> str:
    """Convert a PIL Image to a base64 data URI.

    The image is thumbnailed to ``max_size`` (same cap as
    :func:`_load_image_from_path`) before encoding so in-memory PIL rows and
    file-path rows produce base64 payloads of the same order of magnitude —
    otherwise a caller handing us a 2400x1600 PIL can blow up prompt token
    counts by 10-50x compared with a path-backed row that was already
    resized on load.
    """
    import base64
    import io
    # thumbnail() is in-place; work on a copy so we don't mutate the caller's
    # Image instance (some callers hold on to original resolution elsewhere).
    try:
        safe_img = img.copy()  # type: ignore[union-attr]
        safe_img.thumbnail((max_size, max_size))  # type: ignore[union-attr]
    except Exception:
        safe_img = img
    buf = io.BytesIO()
    safe_img.save(buf, format="PNG")  # type: ignore[union-attr]
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/png;base64,{b64}"


_AUDIO_PATH_EXTS = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus")


def _is_audio_path(value: object) -> bool:
    """File-exists + extension check, analogous to :func:`_is_image_path`."""
    if not isinstance(value, str):
        return False
    if not value.lower().endswith(_AUDIO_PATH_EXTS):
        return False
    try:
        import os
        return os.path.isfile(value)
    except (OSError, ValueError):
        return False


def _audio_path_to_data(path: str) -> Optional[tuple]:
    """Read an audio file from disk and return (base64_data, format).

    Returns ``None`` on any I/O or decoding error. The caller is responsible
    for turning the tuple into an ``AudioContent`` block.
    """
    try:
        import base64
        import os
        with open(path, "rb") as f:
            raw = f.read()
        fmt = os.path.splitext(path)[1].lstrip(".").lower() or "wav"
        return base64.b64encode(raw).decode(), fmt
    except Exception:
        return None


_IMAGE_PATH_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".webp")


def _looks_like_media_path(value: object) -> Optional[str]:
    """Return "image" / "audio" if ``value`` carries a media file extension.

    Unlike :func:`_is_image_path` / :func:`_is_audio_path`, this does NOT
    require the file to exist — it is the "declared intent" check used to
    guard against leaking a media path as plain text when the payload
    cannot be loaded (see :func:`_value_to_content_part`). Leaking the
    path would turn a failed audio/image load into a filename-based text
    classifier (e.g. ``/path/.../Elephant_25.wav`` → model reads "Elephant"
    directly). We'd rather scrub and report the failure loudly.
    """
    if not isinstance(value, str):
        return None
    lower = value.lower()
    if lower.endswith(_IMAGE_PATH_EXTS):
        return "image"
    if lower.endswith(_AUDIO_PATH_EXTS):
        return "audio"
    return None


def _value_to_content_part(value: object) -> Optional[Any]:
    """Convert a row-cell value into a multimodal ContentPart, or None.

    Shared across direct-exec, oracle synthesis, and the cross-modal helpers
    so every code path agrees on which representations count as which
    modality. Accepts:
      - PIL Image → ImageContent (base64 PNG, thumbnailed to 512 px)
      - bytes / bytearray → ImageContent (PNG data URI — caller should
        only pass image bytes; audio bytes without a format hint are
        ambiguous and not handled here)
      - http(s) / data URI string → ImageContent (passed through verbatim)
      - local image path → ImageContent (loaded, thumbnailed, JPEG)
      - local audio path → AudioContent (base64 raw bytes + format)
      - anything else → None (caller treats as plain text)

    If the value *looks* like a media path (extension match) but we fail
    to load it — e.g. the file is missing — we still return None, but
    caller should use :func:`_looks_like_media_path` to distinguish this
    case from a genuine non-media value and scrub the text substitution
    to avoid filename-based data leaks.
    """
    from cadenza.adapters.content_types import AudioContent, ImageContent
    if value is None:
        return None
    if _is_pil_image(value):
        return ImageContent(url=_pil_to_base64_url(value), detail="low")
    if isinstance(value, (bytes, bytearray)):
        import base64
        b64 = base64.b64encode(bytes(value)).decode()
        return ImageContent(url=f"data:image/png;base64,{b64}", detail="low")
    if isinstance(value, str):
        if value.startswith("http://") or value.startswith("https://") or value.startswith("data:"):
            return ImageContent(url=value, detail="low")
        if _is_image_path(value):
            img = _load_image_from_path(value)
            if img is not None:
                return ImageContent(url=_pil_to_base64_url(img), detail="low")
        if _is_audio_path(value):
            payload = _audio_path_to_data(value)
            if payload is not None:
                b64, fmt = payload
                return AudioContent(data=b64, format=fmt)
    return None


def _build_direct_content(
    instruction: str,
    doc: Dict,
    cols: List[str],
    framing: str = "claim",
) -> Union[str, List]:
    """Build a direct-exec user message by substituting ``{col}`` placeholders.

    For text columns, placeholders are replaced with row values. For image
    columns, placeholders are replaced with the actual image content inline
    — i.e. the text is split at the placeholder position and the image is
    inserted there, preceded by a ``[Image: col]`` label so the model can
    align it with the reference in the instruction.

    Image columns that are NOT referenced by a placeholder are appended at
    the end of the message, each with its own label.

    Args:
        instruction: The instruction template (may contain ``{col}`` refs).
        doc: Row data as a dict.
        cols: Ordered list of column names to consider for substitution.
        framing: When no placeholders are present, wrap the row and
            instruction in either ``"Claim: ..."`` (filter) or
            ``"Instruction: ..."`` (map) phrasing.

    Returns:
        Either a plain string (when no images are involved) or a list of
        ``TextContent`` / ``ImageContent`` parts for a multimodal message.
    """
    from cadenza.adapters.content_types import AudioContent, ImageContent, TextContent

    media_cols: List[str] = []           # columns bound to a ContentPart
    media_parts: Dict[str, Any] = {}     # col -> ContentPart
    media_kinds: Dict[str, str] = {}     # col -> "image" | "audio"
    text_substitutions: Dict[str, str] = {}

    for col in cols:
        val = doc.get(col, "")
        part = _value_to_content_part(val)
        if part is None:
            # Anti-leak guard: if the value *looks* like a media path
            # (.wav/.jpg/...) but we couldn't load it, don't substitute
            # the raw path into the prompt — the filename often carries
            # the label we're trying to predict (e.g. ``.../Elephant_25.wav``
            # turns this into a filename-based text classifier). Replace
            # with an explicit unavailable marker.
            declared = _looks_like_media_path(val)
            if declared is not None:
                text_substitutions[col] = f"[{declared} unavailable]"
            else:
                text_substitutions[col] = str(val)
        else:
            media_cols.append(col)
            media_parts[col] = part
            media_kinds[col] = "audio" if isinstance(part, AudioContent) else "image"

    # Substitute non-media columns.
    substituted = instruction
    any_substituted = False
    for col, val in text_substitutions.items():
        placeholder = "{" + col + "}"
        if placeholder in substituted:
            substituted = substituted.replace(placeholder, val)
            any_substituted = True

    # Locate EVERY occurrence of each media placeholder so that prompts with
    # repeated references ("{img}... {img}...") splice content at each spot
    # rather than dropping all-but-the-first occurrence as literal text.
    referenced_cols: List[Tuple[int, str]] = []
    for col in media_cols:
        placeholder = "{" + col + "}"
        start = 0
        while True:
            idx = substituted.find(placeholder, start)
            if idx < 0:
                break
            referenced_cols.append((idx, col))
            start = idx + len(placeholder)
    referenced_cols.sort(key=lambda x: x[0])

    if not media_cols:
        # Plain-text path.
        body = substituted.rstrip(". \n\t")
        if any_substituted:
            return body
        if framing == "instruction":
            return f"Context:\n{_format_row_text(doc)}\n\nInstruction: {body}"
        return f"Context:\n{_format_row_text(doc)}\n\nClaim: {body}"

    # Multimodal path: walk the text, splicing media at their placeholders.
    parts: List = []
    cursor = 0
    used_cols: set = set()
    for idx, col in referenced_cols:
        if idx < cursor:
            continue
        pre = substituted[cursor:idx]
        if pre.strip():
            parts.append(TextContent(text=pre))
        kind = media_kinds[col]
        parts.append(TextContent(text=f"[{kind.capitalize()}: {col}]"))
        parts.append(media_parts[col])
        used_cols.add(col)
        cursor = idx + len("{" + col + "}")

    tail = substituted[cursor:]
    if tail.strip():
        parts.append(TextContent(text=tail))

    # Append any media columns that were not referenced in the instruction.
    unreferenced = [c for c in media_cols if c not in used_cols]
    if unreferenced:
        parts.append(TextContent(text="Additional media for this row:"))
        for col in unreferenced:
            kind = media_kinds[col]
            parts.append(TextContent(text=f"[{kind.capitalize()}: {col}]"))
            parts.append(media_parts[col])

    # Prepend non-media field context when the instruction has no text refs
    # (pure media-based filter: {images} only). Mirrors the oracle path.
    if not any_substituted:
        non_media_text = {
            k: v for k, v in text_substitutions.items()
            if "{" + k + "}" not in instruction
        }
        if non_media_text:
            parts.insert(0, TextContent(
                text=f"Row text fields: {json.dumps(non_media_text, ensure_ascii=False)}"
            ))

    return parts


def _build_oracle_content(
    prompt_text: str, doc: Dict,
) -> Union[str, List]:
    """Build oracle prompt content, using multimodal message if media present.

    Shares the modality-to-ContentPart mapping with
    :func:`_value_to_content_part` so oracle synthesis and direct-exec stay
    on the same inference / encoding rules.

    Args:
        prompt_text: The full prompt text (instruction + task-specific question).
        doc: Row data as a dict. Image / audio values become the appropriate
            ``ImageContent`` / ``AudioContent`` block; everything else is
            serialised into the text context.
    """
    from cadenza.adapters.content_types import AudioContent, ImageContent, TextContent

    text_parts: Dict[str, Any] = {}
    media_parts: List[Tuple[str, Any]] = []  # (column_name, ContentPart)

    for key, value in doc.items():
        part = _value_to_content_part(value)
        if part is not None:
            media_parts.append((key, part))
        else:
            # Anti-leak guard: if a string value looks like a media path
            # but failed to load, don't feed the raw path (often
            # label-bearing, e.g. ``.../Elephant_25.wav``) into the
            # oracle prompt context.
            declared = _looks_like_media_path(value)
            if declared is not None:
                text_parts[key] = f"[{declared} unavailable]"
            else:
                text_parts[key] = value

    if not media_parts:
        # Pure text — return as string (backward compatible)
        if text_parts:
            return f"Row: {json.dumps(text_parts, ensure_ascii=False)}\n\n{prompt_text}"
        return prompt_text

    # Multimodal: text context + media
    parts: List = []
    if text_parts:
        parts.append(TextContent(text=f"Row text fields: {json.dumps(text_parts, ensure_ascii=False)}"))
    for key, part in media_parts:
        kind = "Audio" if isinstance(part, AudioContent) else "Image"
        parts.append(TextContent(text=f"[{kind} column: {key}]"))
        parts.append(part)
    parts.append(TextContent(text=prompt_text))
    return parts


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
