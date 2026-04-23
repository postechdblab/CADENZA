"""
connectors/lotus.py
──────────────────────────────
LotusConnector — monkey-patches LOTUS sem_ops so that
``df.sem_filter / sem_map / sem_join`` are transparently routed through
CadenzaOrchestrator when optimisation is beneficial.

Design
------
* ``install()`` saves the original ``__call__`` methods of LOTUS's three
  DataFrame-accessor classes (``SemFilterDataframe``, ``SemMapDataframe``,
  ``SemJoinDataframe``) and replaces them with wrappers.
* Each wrapper checks ``CadenzaOrchestrator.is_optimization_available()``
  and, if True, delegates to the orchestrator.  Otherwise it falls through
  to the original LOTUS code path — no behaviour change.
* ``uninstall()`` restores the originals.
* ``LotusLMAdapter`` bridges ``lotus.models.LM`` → ``LLMAdapter`` protocol
  so that Cadenza can consume LOTUS's configured language model.
"""
from __future__ import annotations

import contextlib
import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from cadenza.adapters.types import GenerateResult, Message, Usage
from cadenza.common.config import CadenzaConfig
from cadenza.connectors.base import AbstractConnector

logger = logging.getLogger(__name__)


@contextlib.contextmanager
def _direct_exec_scope(config: Any, force: Optional[bool], df_size: int):
    """Temporarily push ``direct_exec_threshold`` so direct-exec fires.

    When ``force=True``, bumps the threshold above ``df_size`` for the
    duration of the call (so orchestrator's ``_should_use_direct_exec``
    returns True regardless of the user's default threshold). Lets
    query .py files opt individual sem_* calls into the direct-exec
    path — useful on small inputs where the BO/oracle overhead
    dominates and a brute-force LLM pass is cheaper.

    ``force=False`` pushes threshold to 0 so even small inputs go
    through the BO path. ``force=None`` is a no-op.
    """
    if force is None:
        yield
        return
    common = getattr(config, "common", None)
    if common is None:
        yield
        return
    saved = getattr(common, "direct_exec_threshold", 0)
    common.direct_exec_threshold = (df_size + 1) if force else 0
    try:
        yield
    finally:
        common.direct_exec_threshold = saved


@contextlib.contextmanager
def _oracle_skip_scope(config: Any, override: Optional[bool]):
    """Temporarily override ``config.common.oracle_skip_enabled`` for one call.

    None → no override (config default applies). True/False → force the value
    for the duration of the scope and restore on exit. Lets per-op query code
    (e.g. a single sem_filter inside a multi-op .py file) opt out of the
    oracle-skip merge where NL↔gold divergence would inject FPs, while
    leaving other ops in the same query unaffected.
    """
    if override is None:
        yield
        return
    common = getattr(config, "common", None)
    if common is None:
        yield
        return
    prev = getattr(common, "oracle_skip_enabled", True)
    common.oracle_skip_enabled = bool(override)
    try:
        yield
    finally:
        common.oracle_skip_enabled = prev


# Map of query-level ``oracle=...`` kwarg → registered LM resource name.
# Each entry swaps all three LLM rungs (planner / cascade default /
# oracle_model) to the named resource for the duration of one sem_* call.
# Add new rows here as new modality-specialised LMs get registered.
_ORACLE_ALIAS_TO_RESOURCE: Dict[str, str] = {
    "audio": "audio-lm",
}


@contextlib.contextmanager
def _oracle_override_scope(rm: Any, config: Any, alias: Optional[str]):
    """Temporarily rebind planner/cascade/oracle LMs to a named resource.

    ``alias`` is a user-supplied tag (e.g. ``"audio"``) that maps to a
    resource registered in ``rm`` (``audio-lm``). When the alias maps
    to nothing or the resource is missing, this is a no-op — the caller
    falls back to the config defaults.

    Passing ``alias=None`` (the default in all sem_* callers) disables
    the swap entirely, preserving existing behaviour for non-audio
    workloads.
    """
    if alias is None:
        yield
        return
    resource_name = _ORACLE_ALIAS_TO_RESOURCE.get(alias)
    if resource_name is None:
        yield
        return
    if rm is None:
        yield
        return
    try:
        from cadenza.resource.tasks import TextGeneration
    except Exception:
        yield
        return
    registry = getattr(rm, "_registry", None)
    if not registry or resource_name not in registry:
        yield
        return

    # Intentionally do NOT swap ``TextGeneration.strong`` (planner) —
    # planner prompts are pure text "design this plan" reasoning with
    # no audio/image content, and audio-only models like
    # ``gpt-4o-mini-audio-preview`` reject text-only calls with 400
    # "This model requires audio content". The planner stays on the
    # default Azure gpt-4.1 strong model. Only the cascade LLM
    # (``default``) and oracle sampling see audio content.
    specs = [TextGeneration.default, TextGeneration.fast]
    roles = getattr(rm, "_roles", None)
    if roles is None:
        yield
        return

    resource_obj = registry.get(resource_name)
    raw_adapter = getattr(resource_obj, "_adapter", resource_obj)

    saved_roles = {str(spec): roles.get(str(spec)) for spec in specs}
    saved_oracle = None
    did_swap_oracle = False
    common = getattr(config, "common", None) if config is not None else None
    if common is not None and hasattr(common, "oracle_model"):
        saved_oracle = common.oracle_model
        did_swap_oracle = True

    try:
        for spec in specs:
            rm.assign(spec, resource_name)
        if did_swap_oracle:
            common.oracle_model = raw_adapter
        yield
    finally:
        for spec_key, prev_name in saved_roles.items():
            if prev_name is None:
                roles.pop(spec_key, None)
            else:
                roles[spec_key] = prev_name
        if did_swap_oracle:
            common.oracle_model = saved_oracle


def _baseline_mode(config: Any) -> bool:
    """True when pipeline_backend is a baseline (aflow / dyflow / coarse).

    In baseline mode, exceptions inside Cadenza must propagate instead of
    silently falling back to LOTUS — otherwise LOTUS does the work and the
    measurement no longer represents the baseline.
    """
    common = getattr(config, "common", None)
    return getattr(common, "pipeline_backend", "cadenza") in ("aflow", "dyflow", "coarse")


# ── LM Adapter Bridge ────────────────────────────────────────────────────────


class LotusLMAdapter:
    """Wraps ``lotus.models.LM`` to satisfy the ``LLMAdapter`` protocol.

    Cadenza expects:
        model: str
        max_batch_size: int
        generate(batch: list[list[Message]], **kw) -> GenerateResult

    LOTUS ``LM`` exposes:
        model: str
        max_batch_size: int
        __call__(messages: list[list[dict]], ...) -> LMOutput
    """

    def __init__(self, lm: Any) -> None:
        self._lm = lm
        logger.debug("[LotusLMAdapter] wrapping LOTUS LM model=%s, max_batch_size=%d",
                      lm.model, lm.max_batch_size)

    @property
    def model(self) -> str:
        return self._lm.model

    @property
    def max_batch_size(self) -> int:
        return self._lm.max_batch_size

    @staticmethod
    def _convert_content(content):
        """Convert Message.content to LOTUS LM format.

        - str → str (text-only, passed through)
        - list[ContentPart] → list[dict] (multimodal, OpenAI API format)

        Without this conversion, multimodal content (images) gets serialized
        as a Python repr string and the LLM never sees the actual image data.
        """
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            from cadenza.adapters.content_types import ImageContent, TextContent
            parts = []
            for part in content:
                if isinstance(part, TextContent):
                    parts.append({"type": "text", "text": part.text})
                elif isinstance(part, ImageContent):
                    parts.append({
                        "type": "image_url",
                        "image_url": {"url": part.url, "detail": part.detail},
                    })
                else:
                    parts.append({"type": "text", "text": str(part)})
            return parts
        return str(content)

    def generate(self, batch: list[list[Message]], **kwargs: Any) -> GenerateResult:
        """Convert Message objects to dicts, call LOTUS LM, wrap result."""
        logger.debug("[LotusLMAdapter] generate called: batch_size=%d, model=%s",
                      len(batch), self.model)

        dict_batch = [
            [{"role": m.role, "content": self._convert_content(m.content)}
             for m in conversation]
            for conversation in batch
        ]

        t0 = time.perf_counter()
        lm_output = self._lm(dict_batch, show_progress_bar=False, **kwargs)
        elapsed = time.perf_counter() - t0

        # Extract usage from LOTUS stats if available
        stats = getattr(self._lm, "stats", None)
        usage = Usage()
        if stats is not None:
            pu = getattr(stats, "physical_usage", None)
            if pu is not None:
                usage = Usage(
                    prompt_tokens=pu.prompt_tokens,
                    completion_tokens=pu.completion_tokens,
                    total_tokens=pu.total_tokens,
                    cost=pu.total_cost,
                    requests=len(batch),
                )

        logger.debug("[LotusLMAdapter] generate done: %d outputs, %.3fs, "
                      "tokens=%d, cost=$%.4f",
                      len(lm_output.outputs), elapsed,
                      usage.total_tokens, usage.cost)

        return GenerateResult(
            outputs=lm_output.outputs,
            usage=usage,
            model=self.model,
        )


# ── Connector ─────────────────────────────────────────────────────────────────


class LotusConnector(AbstractConnector):
    """Attach Cadenza to LOTUS's DataFrame semantic operators.

    Parameters
    ----------
    cadenza_config : CadenzaConfig, optional
        Configuration for the CadenzaOrchestrator.  When ``None``, a
        default config is created that wraps ``lotus.settings.lm`` into
        LotusLMAdapter automatically at call time.
    auto_wrap_lm : bool
        If True (default) and config model fields are None, automatically
        wrap ``lotus.settings.lm`` as planning / oracle / direct-exec
        model at call time.
    """

    def __init__(
        self,
        cadenza_config: Optional[CadenzaConfig] = None,
        auto_wrap_lm: bool = True,
        rm: Any = None,
    ) -> None:
        self._config = cadenza_config
        self._auto_wrap_lm = auto_wrap_lm
        self._rm = rm  # externally constructed ResourceManager (optional)
        self._installed = False
        self._originals: Dict[str, Any] = {}
        self._orchestrator: Any = None  # lazily built

    # ── AbstractConnector interface ───────────────────────────────────────

    @property
    def name(self) -> str:
        return "lotus"

    def is_available(self) -> bool:
        try:
            import lotus  # noqa: F401
            return True
        except ImportError:
            return False

    def install(self) -> None:
        """Monkey-patch LOTUS sem_ops to route through Cadenza."""
        if self._installed:
            logger.warning("LotusConnector is already installed.")
            return

        if not self.is_available():
            raise RuntimeError(
                "Cannot install LotusConnector: 'lotus' package is not importable. "
                "Make sure LOTUS is installed in the current environment."
            )

        from lotus.sem_ops.sem_filter import SemFilterDataframe
        from lotus.sem_ops.sem_map import SemMapDataframe
        from lotus.sem_ops.sem_join import SemJoinDataframe
        from lotus.sem_ops.sem_extract import SemExtractDataFrame
        from lotus.sem_ops.sem_agg import SemAggDataframe
        from lotus.sem_ops.sem_topk import SemTopKDataframe

        # Save originals
        self._originals["filter"] = SemFilterDataframe.__call__
        self._originals["map"] = SemMapDataframe.__call__
        self._originals["join"] = SemJoinDataframe.__call__
        self._originals["extract"] = SemExtractDataFrame.__call__
        self._originals["agg"] = SemAggDataframe.__call__
        self._originals["topk"] = SemTopKDataframe.__call__

        connector = self  # closure reference

        # ── Patched sem_filter ────────────────────────────────────────────

        def _patched_filter(self_accessor, user_instruction, **kwargs):
            df = self_accessor._obj
            orch = connector._get_orchestrator()
            config = connector._resolve_config()
            cols = _parse_lotus_cols(user_instruction)
            # Per-call override for oracle-skip merge. None → use config default.
            # LOTUS fallback doesn't understand these kwargs, so pop early.
            oracle_skip_override = kwargs.pop("oracle_skip", None)
            oracle_alias = kwargs.pop("oracle", None)
            direct_exec_override = kwargs.pop("direct_exec", None)
            seed_examples = kwargs.pop("seed_examples", None)

            logger.info("[LotusConnector] sem_filter called: rows=%d, cols=%s, instruction='%s'",
                        len(df), cols, _truncate(user_instruction))

            if orch is not None and _should_use_cadenza(df, config):
                logger.info("[LotusConnector] sem_filter -> Cadenza (rows=%d > threshold=%d)",
                            len(df), config.common.direct_exec_threshold)
                t0 = time.perf_counter()
                with _oracle_skip_scope(config, oracle_skip_override), _oracle_override_scope(connector._rm, config, oracle_alias), _direct_exec_scope(config, direct_exec_override, len(df)):
                    try:
                        result_df, stats = orch.sem_filter(
                            instruction=user_instruction,
                            df=df,
                            cols=cols,
                            cadenza_config=config,
                            seed_examples=seed_examples,
                        )
                        elapsed = time.perf_counter() - t0
                        logger.info("[LotusConnector] sem_filter done: %d -> %d rows, %.3fs",
                                    len(df), len(result_df), elapsed)
                        if stats:
                            logger.debug("[LotusConnector] sem_filter stats: %s", stats)
                        if kwargs.get("return_stats", False):
                            return result_df, stats
                        return result_df
                    except Exception:
                        logger.exception("[LotusConnector] sem_filter failed in Cadenza")
                        if _baseline_mode(config):
                            raise
                        logger.warning("[LotusConnector] falling back to LOTUS")

            logger.info("[LotusConnector] sem_filter -> LOTUS (original path)")
            return connector._originals["filter"](self_accessor, user_instruction, **kwargs)

        # ── Patched sem_map ───────────────────────────────────────────────

        def _patched_map(self_accessor, user_instruction, **kwargs):
            df = self_accessor._obj
            orch = connector._get_orchestrator()
            config = connector._resolve_config()
            cols = _parse_lotus_cols(user_instruction)
            suffix = kwargs.get("suffix", "_map")
            oracle_skip_override = kwargs.pop("oracle_skip", None)
            oracle_alias = kwargs.pop("oracle", None)
            direct_exec_override = kwargs.pop("direct_exec", None)

            logger.info("[LotusConnector] sem_map called: rows=%d, cols=%s, suffix='%s', "
                        "instruction='%s'",
                        len(df), cols, suffix, _truncate(user_instruction))

            if orch is not None and _should_use_cadenza(df, config):
                logger.info("[LotusConnector] sem_map -> Cadenza (rows=%d > threshold=%d)",
                            len(df), config.common.direct_exec_threshold)
                t0 = time.perf_counter()
                with _oracle_skip_scope(config, oracle_skip_override), _oracle_override_scope(connector._rm, config, oracle_alias), _direct_exec_scope(config, direct_exec_override, len(df)):
                    try:
                        result_df, stats = orch.sem_map(
                            instruction=user_instruction,
                            df=df,
                            suffix=suffix,
                            cols=cols,
                            cadenza_config=config,
                        )
                        elapsed = time.perf_counter() - t0
                        logger.info("[LotusConnector] sem_map done: %d rows, suffix='%s', %.3fs",
                                    len(result_df), suffix, elapsed)
                        if stats:
                            logger.debug("[LotusConnector] sem_map stats: %s", stats)
                        return result_df
                    except Exception:
                        logger.exception("[LotusConnector] sem_map failed in Cadenza")
                        if _baseline_mode(config):
                            raise
                        logger.warning("[LotusConnector] falling back to LOTUS")

            logger.info("[LotusConnector] sem_map -> LOTUS (original path)")
            return connector._originals["map"](self_accessor, user_instruction, **kwargs)

        # ── Patched sem_join ──────────────────────────────────────────────

        def _patched_join(self_accessor, other, join_instruction, **kwargs):
            df = self_accessor._obj
            orch = connector._get_orchestrator()
            config = connector._resolve_config()
            oracle_skip_override = kwargs.pop("oracle_skip", None)
            oracle_alias = kwargs.pop("oracle", None)
            direct_exec_override = kwargs.pop("direct_exec", None)
            seed_examples = kwargs.pop("seed_examples", None)

            if isinstance(other, pd.Series):
                if other.name is None:
                    logger.warning("[LotusConnector] sem_join: other Series has no name, "
                                   "falling back to LOTUS")
                    return connector._originals["join"](
                        self_accessor, other, join_instruction, **kwargs
                    )
                other = pd.DataFrame({other.name: other})

            left_on_map, right_on_map = _parse_join_cols(
                join_instruction, df, other
            )
            cartesian_size = len(df) * len(other)

            logger.info("[LotusConnector] sem_join called: left=%d rows, right=%d rows, "
                        "cartesian=%d, left_cols=%s, right_cols=%s, instruction='%s'",
                        len(df), len(other), cartesian_size,
                        list(left_on_map.keys()), list(right_on_map.keys()),
                        _truncate(join_instruction))

            if orch is not None and _should_use_cadenza(df, config, other):
                logger.info("[LotusConnector] sem_join -> Cadenza (cartesian=%d > threshold=%d)",
                            cartesian_size, config.common.direct_exec_threshold)
                t0 = time.perf_counter()
                with _oracle_skip_scope(config, oracle_skip_override), _oracle_override_scope(connector._rm, config, oracle_alias), _direct_exec_scope(config, direct_exec_override, cartesian_size):
                    try:
                        result_df, stats = orch.sem_join(
                            l1=df,
                            l2=other,
                            instruction=join_instruction,
                            left_on_map=left_on_map,
                            right_on_map=right_on_map,
                            cadenza_config=config,
                            seed_examples=seed_examples,
                        )
                        elapsed = time.perf_counter() - t0
                        logger.info("[LotusConnector] sem_join done: %d matched pairs, %.3fs",
                                    len(result_df), elapsed)
                        if stats:
                            logger.debug("[LotusConnector] sem_join stats: %s", stats)
                        if kwargs.get("return_stats", False):
                            return result_df, stats
                        return result_df
                    except Exception:
                        logger.exception("[LotusConnector] sem_join failed in Cadenza")
                        if _baseline_mode(config):
                            raise
                        logger.warning("[LotusConnector] falling back to LOTUS")

            logger.info("[LotusConnector] sem_join -> LOTUS (original path)")
            return connector._originals["join"](
                self_accessor, other, join_instruction, **kwargs
            )

        # ── Patched sem_extract ──────────────────────────────────────────

        def _patched_extract(self_accessor, input_cols, output_cols, **kwargs):
            df = self_accessor._obj
            orch = connector._get_orchestrator()
            config = connector._resolve_config()
            oracle_skip_override = kwargs.pop("oracle_skip", None)
            oracle_alias = kwargs.pop("oracle", None)
            direct_exec_override = kwargs.pop("direct_exec", None)

            logger.info("[LotusConnector] sem_extract called: rows=%d, input_cols=%s, "
                        "output_cols=%s",
                        len(df), input_cols, list(output_cols.keys()))

            if orch is not None and _should_use_cadenza(df, config):
                logger.info("[LotusConnector] sem_extract -> Cadenza (rows=%d)", len(df))
                t0 = time.perf_counter()
                with _oracle_skip_scope(config, oracle_skip_override), _oracle_override_scope(connector._rm, config, oracle_alias), _direct_exec_scope(config, direct_exec_override, len(df)):
                    try:
                        result_df, stats = orch.sem_extract(
                            df=df,
                            input_cols=input_cols,
                            output_cols=output_cols,
                            cadenza_config=config,
                        )
                        elapsed = time.perf_counter() - t0
                        logger.info("[LotusConnector] sem_extract done: %d rows, "
                                    "%d new cols, %.3fs",
                                    len(result_df), len(output_cols), elapsed)
                        if stats:
                            logger.debug("[LotusConnector] sem_extract stats: %s", stats)
                        return result_df
                    except Exception:
                        logger.exception("[LotusConnector] sem_extract failed in Cadenza")
                        if _baseline_mode(config):
                            raise
                        logger.warning("[LotusConnector] falling back to LOTUS")

            logger.info("[LotusConnector] sem_extract -> LOTUS (original path)")
            return connector._originals["extract"](
                self_accessor, input_cols, output_cols, **kwargs
            )

        # ── Patched sem_agg ──────────────────────────────────────────────

        def _patched_agg(self_accessor, user_instruction, all_cols=False,
                         suffix="_output", group_by=None, **kwargs):
            df = self_accessor._obj
            orch = connector._get_orchestrator()
            config = connector._resolve_config()

            if all_cols:
                cols = list(df.columns)
            else:
                cols = _parse_lotus_cols(user_instruction)

            logger.info("[LotusConnector] sem_agg called: rows=%d, cols=%s, "
                        "group_by=%s, instruction='%s'",
                        len(df), cols, group_by, _truncate(user_instruction))

            if orch is not None and _should_use_cadenza(df, config):
                logger.info("[LotusConnector] sem_agg -> Cadenza (rows=%d)", len(df))
                t0 = time.perf_counter()
                try:
                    result_df, stats = orch.sem_agg(
                        instruction=user_instruction,
                        df=df,
                        cols=cols or None,
                        group_by=group_by,
                        suffix=suffix,
                        cadenza_config=config,
                    )
                    elapsed = time.perf_counter() - t0
                    logger.info("[LotusConnector] sem_agg done: %d result rows, %.3fs",
                                len(result_df), elapsed)
                    if stats:
                        logger.debug("[LotusConnector] sem_agg stats: %s", stats)
                    return result_df
                except Exception:
                    logger.exception("[LotusConnector] sem_agg failed in Cadenza")
                    if _baseline_mode(config):
                        raise
                    logger.warning("[LotusConnector] falling back to LOTUS")

            logger.info("[LotusConnector] sem_agg -> LOTUS (original path)")
            return connector._originals["agg"](
                self_accessor, user_instruction, all_cols=all_cols,
                suffix=suffix, group_by=group_by, **kwargs
            )

        # ── Patched sem_topk ─────────────────────────────────────────────

        def _patched_topk(self_accessor, user_instruction, K, **kwargs):
            df = self_accessor._obj
            orch = connector._get_orchestrator()
            config = connector._resolve_config()
            cols = _parse_lotus_cols(user_instruction)

            logger.info("[LotusConnector] sem_topk called: rows=%d, K=%d, cols=%s, "
                        "instruction='%s'",
                        len(df), K, cols, _truncate(user_instruction))

            if orch is not None and _should_use_cadenza(df, config):
                logger.info("[LotusConnector] sem_topk -> Cadenza (rows=%d, K=%d)", len(df), K)
                t0 = time.perf_counter()
                try:
                    result_df, stats = orch.sem_topk(
                        instruction=user_instruction,
                        df=df,
                        k=K,
                        cols=cols or None,
                        cadenza_config=config,
                    )
                    elapsed = time.perf_counter() - t0
                    logger.info("[LotusConnector] sem_topk done: %d rows, %.3fs",
                                len(result_df), elapsed)
                    if stats:
                        logger.debug("[LotusConnector] sem_topk stats: %s", stats)
                    if kwargs.get("return_stats", False):
                        return result_df, stats
                    return result_df
                except Exception:
                    logger.exception("[LotusConnector] sem_topk failed in Cadenza")
                    if _baseline_mode(config):
                        raise
                    logger.warning("[LotusConnector] falling back to LOTUS")

            logger.info("[LotusConnector] sem_topk -> LOTUS (original path)")
            return connector._originals["topk"](
                self_accessor, user_instruction, K, **kwargs
            )

        # Apply patches
        SemFilterDataframe.__call__ = _patched_filter
        SemMapDataframe.__call__ = _patched_map
        SemJoinDataframe.__call__ = _patched_join
        SemExtractDataFrame.__call__ = _patched_extract
        SemAggDataframe.__call__ = _patched_agg
        SemTopKDataframe.__call__ = _patched_topk

        # Patch LOTUS LM._get_top_choice to return empty string instead of
        # raising on content-filter / safety blocks. This prevents one row
        # from killing an entire batch (e.g., Azure content filter triggers
        # on a movie review).
        self._patch_lotus_lm_safety()

        self._installed = True
        logger.info("[LotusConnector] installed — patched sem_filter, sem_map, sem_join, "
                    "sem_extract, sem_agg, sem_topk")
        logger.info("[LotusConnector]   auto_wrap_lm=%s, custom_config=%s",
                    self._auto_wrap_lm, self._config is not None)

    def _patch_lotus_lm_safety(self) -> None:
        """Make LOTUS LM tolerant to content-filter / safety blocks.

        Azure OpenAI returns ``content=None`` with ``finish_reason=content_filter``
        when a request triggers safety filters. LOTUS's ``_get_top_choice``
        raises ``ValueError`` on this, killing the whole batch. This patch
        replaces it with a lenient version that logs a warning and returns
        an empty string for filtered responses.
        """
        try:
            from lotus.models import lm as lm_module
        except ImportError:
            return

        if getattr(lm_module.LM, "_cadenza_safety_patched", False):
            return

        original_get_top_choice = lm_module.LM._get_top_choice

        def lenient_get_top_choice(self_lm, response):
            try:
                return original_get_top_choice(self_lm, response)
            except ValueError as e:
                msg = str(e)
                if "No content in response" in msg:
                    finish = None
                    try:
                        finish = response.choices[0].finish_reason
                    except Exception:
                        pass
                    logger.warning(
                        "[LotusConnector] LLM returned empty content "
                        "(finish_reason=%s) — substituting empty string",
                        finish,
                    )
                    return ""
                raise

        lm_module.LM._get_top_choice = lenient_get_top_choice
        lm_module.LM._cadenza_safety_patched = True
        logger.info("[LotusConnector] patched lotus.LM._get_top_choice for content-filter tolerance")

    def uninstall(self) -> None:
        """Restore original LOTUS sem_ops."""
        if not self._installed:
            logger.warning("LotusConnector is not installed.")
            return

        from lotus.sem_ops.sem_filter import SemFilterDataframe
        from lotus.sem_ops.sem_map import SemMapDataframe
        from lotus.sem_ops.sem_join import SemJoinDataframe
        from lotus.sem_ops.sem_extract import SemExtractDataFrame
        from lotus.sem_ops.sem_agg import SemAggDataframe
        from lotus.sem_ops.sem_topk import SemTopKDataframe

        SemFilterDataframe.__call__ = self._originals["filter"]
        SemMapDataframe.__call__ = self._originals["map"]
        SemJoinDataframe.__call__ = self._originals["join"]
        SemExtractDataFrame.__call__ = self._originals["extract"]
        SemAggDataframe.__call__ = self._originals["agg"]
        SemTopKDataframe.__call__ = self._originals["topk"]

        self._originals.clear()
        self._installed = False
        self._orchestrator = None
        logger.info("[LotusConnector] uninstalled — all sem_ops restored")

    # ── Internal helpers ──────────────────────────────────────────────────

    def _resolve_config(self) -> CadenzaConfig:
        """Build effective config, auto-wrapping LOTUS LM if needed."""
        config = self._config or CadenzaConfig.default()

        if not self._auto_wrap_lm:
            logger.debug("[LotusConnector] auto_wrap_lm=False, using config as-is")
            return config

        import lotus

        lm = lotus.settings.lm
        if lm is None:
            logger.debug("[LotusConnector] lotus.settings.lm is None, skipping auto-wrap")
            return config

        adapter = LotusLMAdapter(lm)

        if config.logical.planning_model is None:
            config.logical.planning_model = adapter
            logger.debug("[LotusConnector] auto-wrapped lotus.settings.lm (%s) as planning_model",
                         lm.model)

        if config.common.oracle_model is None:
            config.common.oracle_model = adapter
            logger.debug("[LotusConnector] auto-wrapped lotus.settings.lm (%s) as oracle_model",
                         lm.model)

        # Default execution-tier threshold for auto-wrap convenience
        if config.common.direct_exec_threshold <= 0:
            config.common.direct_exec_threshold = 10

        return config

    def _get_orchestrator(self) -> Any:
        """Lazily build CadenzaOrchestrator."""
        if self._orchestrator is not None:
            return self._orchestrator

        logger.info("[LotusConnector] building CadenzaOrchestrator (first call)...")
        t0 = time.perf_counter()
        try:
            from cadenza.catalog import CADENZA_CATALOG
            from cadenza.orchestrator import CadenzaOrchestrator
            from cadenza.adapters.registry import ClientRegistry
            from cadenza.resource.resource_manager import ResourceManager, set_resource_manager
            from cadenza.resource.tasks import TextGeneration

            config = self._resolve_config()
            catalog = CADENZA_CATALOG
            n_logical = len(catalog.logical_ops)
            n_physical = len(catalog.physical_impls)
            logger.info("[LotusConnector] catalog loaded: %d logical ops, %d physical impls",
                        n_logical, n_physical)

            if self._rm is not None:
                # Externally-built ResourceManager: use as-is. Caller is
                # responsible for registering adapters and assigning
                # TextGeneration.default / .strong roles.
                rm = self._rm
                logger.info("[LotusConnector] using externally provided ResourceManager")
            else:
                # Build internal RM from config slots. Auto-assigns the first
                # registered LLM to TextGeneration.default; with auto_wrap_lm
                # this means the wrapped lotus.settings.lm becomes the default.
                registry = ClientRegistry()
                seen: Dict[str, Any] = {}
                for adapter in (config.logical.planning_model, config.common.oracle_model):
                    if adapter is None:
                        continue
                    name = getattr(adapter, "model", None) or "default-lm"
                    if name in seen:
                        continue
                    registry.register_llm(name, adapter)
                    seen[name] = adapter
                    logger.info("[LotusConnector] registered LLM '%s' in ClientRegistry", name)

                rm = ResourceManager(registry=registry, auto_discover=True)
                # If planning and oracle differ, pin .strong → planning so kernel
                # code that asks for the strong tier (rare) gets the planning model.
                plan_adapter = config.logical.planning_model
                if plan_adapter is not None:
                    plan_name = getattr(plan_adapter, "model", None) or "default-lm"
                    if plan_name in rm.list_names():
                        try:
                            rm.assign(TextGeneration.strong, plan_name)
                        except KeyError:
                            pass

            set_resource_manager(rm)

            self._orchestrator = CadenzaOrchestrator(
                catalog=catalog,
                config=config,
                rm=rm,
            )
            elapsed = time.perf_counter() - t0
            logger.info("[LotusConnector] CadenzaOrchestrator ready (%.3fs)", elapsed)
            logger.debug("[LotusConnector] config:\n%s", config.summary())
            return self._orchestrator
        except Exception as e:
            elapsed = time.perf_counter() - t0
            logger.warning("[LotusConnector] failed to build CadenzaOrchestrator (%.3fs): %s "
                           "— all calls will fall back to LOTUS", elapsed, e)
            return None


# ── Module-level utilities ────────────────────────────────────────────────────


def _truncate(s: str, max_len: int = 80) -> str:
    """Truncate a string for log readability."""
    return s if len(s) <= max_len else s[:max_len] + "..."


def _should_use_cadenza(
    df: pd.DataFrame,
    config: Optional[CadenzaConfig],
    df_2: Optional[pd.DataFrame] = None,
) -> bool:
    """Decide whether Cadenza should handle this operator.

    Always True when a Cadenza config is present. The orchestrator itself
    decides between full optimization (large inputs) and the direct-exec
    branch (small inputs, below ``direct_exec_threshold``).
    """
    if config is None:
        return False
    return True


def _parse_lotus_cols(instruction: str) -> list[str]:
    """Extract {column_name} references from a LOTUS instruction string.

    LOTUS instructions use ``{col}`` syntax, same as
    ``lotus.nl_expression.parse_cols``.
    """
    import re
    return re.findall(r"\{(\w+)\}", instruction)


def _parse_join_cols(
    instruction: str,
    left_df: pd.DataFrame,
    right_df: pd.DataFrame,
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Parse join instruction into left_on_map / right_on_map.

    Handles LOTUS conventions:
        - ``{col:left}`` / ``{col:right}`` explicit markers
        - Plain ``{col}`` matched to whichever DataFrame owns the column
    """
    import re
    tokens = re.findall(r"\{(\w+(?::(?:left|right))?)\}", instruction)

    left_on_map: Dict[str, str] = {}
    right_on_map: Dict[str, str] = {}

    for token in tokens:
        if ":left" in token:
            real = token.split(":left")[0]
            left_on_map[real] = token
        elif ":right" in token:
            real = token.split(":right")[0]
            right_on_map[real] = token
        elif token in left_df.columns and token not in right_df.columns:
            left_on_map[token] = token
        elif token in right_df.columns and token not in left_df.columns:
            right_on_map[token] = token

    return left_on_map, right_on_map
