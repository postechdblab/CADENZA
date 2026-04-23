"""
baselines/aflow/aflow.py
─────────────────────────
AFlow baseline planner — MCTS-based code search that generates Python
workflow functions instead of Plan DAGs.

Ported from lotus/cadenza/aflow/aflow.py with lotus dependencies removed.
Uses cadenza-new's adapter protocol (LLMAdapter.generate) and
ResourceManager.track_cost() / CostTracker.profile().

This is an experimental baseline for comparison purposes only.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import logging
import math
import os
import random
import re
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from cadenza.adapters.types import Message

logger = logging.getLogger(__name__)

# =============================================================================
# Small utilities
# =============================================================================

_CODE_FENCE_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def _now_compact() -> str:
    return time.strftime("%Y%m%d_%H%M%S", time.localtime())


def _safe_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str)


def _extract_code(text: str) -> str:
    """
    Accept either raw code or ```python ...``` fenced code; return the inner code.
    """
    s = (text or "").strip()
    m = _CODE_FENCE_RE.search(s)
    if m:
        s = (m.group(1) or "").strip()
    return s.strip()


def _normalize_code_for_sig(code: str) -> str:
    """
    Normalize code to detect logical duplicates:
    - strip outer whitespace
    - drop trailing spaces
    - drop pure comment lines like "# mutation_nonce: ..."
    """
    lines = []
    for ln in (code or "").splitlines():
        s = ln.rstrip()
        if s.strip().startswith("# mutation_nonce:"):
            continue
        lines.append(s)
    return "\n".join(lines).strip()


def _sha256_text(s: str) -> str:
    return hashlib.sha256((s or "").encode("utf-8")).hexdigest()


def _code_sig(code: str) -> str:
    return _sha256_text(_normalize_code_for_sig(code))


def _snip(s: Optional[str], n: int = 240) -> str:
    if not s:
        return ""
    s = s.replace("\n", " ")
    return (s[:n] + "...") if len(s) > n else s


# =============================================================================
# Tool catalog (for prompting)
# =============================================================================

def _pydantic_fields_keys(schema: Any) -> List[str]:
    """
    Support both pydantic v2 (model_fields) and v1 (__fields__).
    """
    try:
        mf = getattr(schema, "model_fields", None)
        if isinstance(mf, dict):
            return list(mf.keys())
    except Exception:
        pass
    try:
        ff = getattr(schema, "__fields__", None)
        if isinstance(ff, dict):
            return list(ff.keys())
    except Exception:
        pass
    return []


def _tool_index(resource_manager: Any) -> Dict[str, Any]:
    """
    Build a compact catalog of resources/tools the planner may call from code.
    """
    deny = {"AzureGpt5Resource", "AzureGpt41Resource"}
    tools: Dict[str, Any] = {}
    reg = getattr(resource_manager, "_registry", {}) or {}

    for tool_name, res in reg.items():
        cls = getattr(res, "__class__", type("X", (), {})).__name__
        if str(tool_name) in deny or cls in deny:
            continue

        inp = _pydantic_fields_keys(getattr(res, "input_schema", None))
        out = _pydantic_fields_keys(getattr(res, "output_schema", None))
        desc = (getattr(res, "base_description", "") or "").strip()

        tools[str(tool_name)] = {
            "name": str(tool_name),
            "inputs": inp,
            "outputs": out,
            "description": desc[:320],
        }

    return tools


# =============================================================================
# Planner call — uses cadenza-new's LLMAdapter.generate() protocol
# =============================================================================

def _call_planner(model: Any, prompt: str, *, temperature: float = 0.2) -> str:
    """Call the planner LLM using the cadenza adapter protocol.

    The model should implement the LLMAdapter protocol:
        model.generate(batch: list[list[Message]], **kwargs) -> GenerateResult
    """
    msgs = [
        Message(role="system", content="Output ONLY valid Python code. No markdown. No JSON. No explanations."),
        Message(role="user", content=prompt),
    ]

    result = model.generate([msgs], temperature=temperature)
    if result.outputs:
        return result.outputs[0] or ""
    return ""


# =============================================================================
# Candidate code safety + compilation
# =============================================================================

_FORBIDDEN_PATTERNS = [
    r"\bimport\b",
    r"\bfrom\s+\w+(\.\w+)*\s+import\b",
    r"__import__",
    r"\bopen\s*\(",
    r"\bos\.",
    r"\bpathlib\b",
    r"\bsubprocess\b",
    r"\bsocket\b",
    r"\brequests\b",
    r"\burllib\b",
    r"\bhttp\b",
    r"\bexec\s*\(",
    r"\beval\s*\(",
    r"\bcompile\s*\(",
    r"\bglobals\s*\(",
    r"\blocals\s*\(",
    r"__builtins__",
]


def _basic_code_safety_check(code: str) -> None:
    """
    Lightweight guardrail. Not a sandbox, but stops the obvious foot-guns.
    """
    s = (code or "").lower()
    hits = []
    for pat in _FORBIDDEN_PATTERNS:
        try:
            if re.search(pat, s):
                hits.append(pat)
        except Exception:
            continue
    if hits:
        raise ValueError(f"Unsafe code pattern(s) detected: {hits}")


_SAFE_BUILTINS: Dict[str, Any] = {
    # basic types / constructors
    "None": None,
    "True": True,
    "False": False,
    "len": len,
    "range": range,
    "min": min,
    "max": max,
    "sum": sum,
    "abs": abs,
    "round": round,
    "pow": pow,
    "divmod": divmod,
    "float": float,
    "int": int,
    "str": str,
    "bool": bool,
    "dict": dict,
    "list": list,
    "set": set,
    "frozenset": frozenset,
    "tuple": tuple,
    "enumerate": enumerate,
    "zip": zip,
    "map": map,
    "filter": filter,
    "reversed": reversed,
    "sorted": sorted,
    "any": any,
    "all": all,
    "print": print,
    "repr": repr,
    # predicates the LLM routinely reaches for
    "isinstance": isinstance,
    "issubclass": issubclass,
    "hasattr": hasattr,
    "getattr": getattr,
    "setattr": setattr,
    "callable": callable,
    "type": type,
    # exceptions
    "Exception": Exception,
    "ValueError": ValueError,
    "KeyError": KeyError,
    "TypeError": TypeError,
    "RuntimeError": RuntimeError,
    "AttributeError": AttributeError,
    "IndexError": IndexError,
    "NameError": NameError,
    "StopIteration": StopIteration,
}


_IMPORT_LINE_RE = re.compile(
    r"^[ \t]*(?:from[ \t]+[\w\.]+[ \t]+import[ \t]+.*|import[ \t]+.+)$",
    flags=re.MULTILINE,
)


def _strip_imports(code: str) -> str:
    """Strip top-level ``import`` / ``from ... import`` lines.

    The workflow exec environment already provides ``pd``, ``np``,
    ``math``, ``re`` — so imports the LLM tends to add (``import
    numpy as np`` etc.) are redundant. Stripping them lets
    _basic_code_safety_check's ``\\bimport\\b`` guard stop flagging
    benign LLM output. Non-stdlib imports become NameError at exec
    time, which MCTS scores as invalid — same as before.
    """
    return _IMPORT_LINE_RE.sub("", code)


def _compile_workflow(code: str) -> Callable[[pd.DataFrame, Any], pd.DataFrame]:
    """
    Compile candidate code into a callable `workflow(df, rm) -> pd.DataFrame`.
    """
    code = _extract_code(code)
    if not code:
        raise ValueError("Empty workflow code")

    # LLMs frequently ignore the prompt's "No imports" rule. Strip
    # those lines before the safety scan — the exec env already has
    # pd/np/math/re loaded, so benign imports become no-ops, and
    # unknown modules fail at exec as NameError (MCTS scores -1e12).
    code = _strip_imports(code)

    _basic_code_safety_check(code)

    env: Dict[str, Any] = {
        "__builtins__": _SAFE_BUILTINS,
        "pd": pd,
        "np": np,
        "math": math,
        "re": re,
    }
    loc: Dict[str, Any] = {}
    exec(code, env, loc)  # noqa: S102

    wf = loc.get("workflow", None) or env.get("workflow", None)
    if not callable(wf):
        raise ValueError("Code must define a callable function named `workflow(df, rm)`")

    # Best-effort signature check (non-fatal)
    try:
        sig = inspect.signature(wf)
        if len(sig.parameters) < 2:
            raise ValueError("`workflow` must accept at least (df, rm)")
    except Exception:
        pass

    return wf  # type: ignore[return-value]


# =============================================================================
# Tracing wrappers (to visualize what happened)
# =============================================================================

def _normalize_any_to_df(x: Any, index: pd.Index) -> pd.DataFrame:
    if x is None:
        return pd.DataFrame(index=index)
    if isinstance(x, pd.DataFrame):
        return x.reindex(index)
    if isinstance(x, pd.Series):
        return x.to_frame().reindex(index)
    if isinstance(x, dict):
        try:
            return pd.DataFrame(x, index=index)
        except Exception:
            df = pd.DataFrame(index=index)
            for k, v in x.items():
                df[k] = v
            return df
    try:
        df = pd.DataFrame(x)
        return df.reindex(index)
    except Exception:
        return pd.DataFrame(index=index)


class _TracingTool:
    def __init__(self, *, name: str, tool: Any, trace: List[Dict[str, Any]]) -> None:
        self._name = name
        self._tool = tool
        self._trace = trace

    def _record(self, rec: Dict[str, Any]) -> None:
        rec["tool"] = self._name
        self._trace.append(rec)

    def _invoke(self, method: str, in_df: Any) -> Any:
        t0 = time.perf_counter()
        rows = None
        cols = None
        try:
            if isinstance(in_df, pd.DataFrame):
                rows = int(len(in_df))
                cols = list(in_df.columns)
            elif isinstance(in_df, dict):
                cols = list(in_df.keys())
        except Exception:
            pass

        err = None
        out = None
        try:
            fn = getattr(self._tool, method, None)
            if callable(fn):
                out = fn(in_df)
            elif callable(self._tool):
                out = self._tool(in_df)
                method = "__call__"
            else:
                raise TypeError(f"Tool '{self._name}' is not callable and has no method '{method}'")
            return out
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            raise
        finally:
            dt = time.perf_counter() - t0
            out_cols = None
            out_kind = None
            try:
                out_kind = type(out).__name__ if out is not None else None
                if out is not None:
                    if isinstance(out, pd.DataFrame):
                        out_cols = list(out.columns)
                    elif isinstance(out, dict):
                        out_cols = list(out.keys())
            except Exception:
                pass
            self._record(
                {
                    "method": method,
                    "rows": rows,
                    "input_cols": cols,
                    "latency_s": dt,
                    "out_kind": out_kind,
                    "out_cols": out_cols,
                    "error": err,
                }
            )

    def predict_batch(self, in_df: Any) -> Any:
        return self._invoke("predict_batch", in_df)

    def predict(self, in_df: Any) -> Any:
        return self._invoke("predict", in_df)

    def __call__(self, in_df: Any) -> Any:
        return self._invoke("__call__", in_df)


class _TracingResourceManager:
    def __init__(self, rm: Any, trace: List[Dict[str, Any]]) -> None:
        self._rm = rm
        self._trace = trace

    def get(self, name: str) -> Any:
        tool = self._rm.get(name)
        return _TracingTool(name=str(name), tool=tool, trace=self._trace)

    def __getattr__(self, k: str) -> Any:
        return getattr(self._rm, k)


# =============================================================================
# Quality computation (robust + debuggable)
# =============================================================================

def _pick_numeric_from_result(x: Any) -> Optional[float]:
    if x is None:
        return None
    if isinstance(x, (int, float, np.number)):
        try:
            return float(x)
        except Exception:
            return None
    if isinstance(x, (list, tuple)) and x:
        for v in x:
            out = _pick_numeric_from_result(v)
            if out is not None:
                return out
        return None
    if isinstance(x, dict):
        keys = ["quality", "score", "f1", "accuracy", "acc", "ari", "rouge", "em", "exact_match"]
        for k in keys:
            if k in x:
                out = _pick_numeric_from_result(x.get(k))
                if out is not None:
                    return out
        for v in x.values():
            out = _pick_numeric_from_result(v)
            if out is not None:
                return out
        return None
    return None


def _compute_quality(
    evaluator: Any,
    pred_df: pd.DataFrame,
    val_df: Optional[pd.DataFrame],
    gt_df: Optional[pd.DataFrame],
) -> Tuple[Optional[float], Optional[str], Any]:
    """
    Returns: (quality_float_or_None, error_or_None, raw_result)
    """
    if evaluator is None:
        return None, "evaluator is None", None
    if gt_df is None:
        return None, "ground_truth_data is None", None

    try:
        if isinstance(gt_df, pd.DataFrame) and isinstance(pred_df, pd.DataFrame):
            if pred_df.index.equals(gt_df.index):
                pass
            else:
                if pred_df.index.isin(gt_df.index).all():
                    gt_df = gt_df.reindex(pred_df.index)
    except Exception:
        pass

    raw = None
    try:
        for name in ("evaluate", "score"):
            fn = getattr(evaluator, name, None)
            if callable(fn):
                try:
                    raw = fn(pred_df, gt_df)
                except TypeError:
                    raw = fn(pred_df, gt_df, val_df)
                q = _pick_numeric_from_result(raw)
                if q is None:
                    return 0.0, f"evaluator.{name} returned non-numeric: {type(raw).__name__}", raw
                return float(q), None, raw

        if callable(evaluator):
            try:
                raw = evaluator(pred_df, gt_df)
            except TypeError:
                raw = evaluator(pred_df, gt_df, val_df)
            q = _pick_numeric_from_result(raw)
            if q is None:
                return 0.0, f"evaluator() returned non-numeric: {type(raw).__name__}", raw
            return float(q), None, raw

        return 0.0, "evaluator has no evaluate/score and is not callable", None

    except Exception as e:
        return 0.0, f"{type(e).__name__}: {e}", raw


# =============================================================================
# Exec result + reward
# =============================================================================

@dataclass
class ExecResult:
    df: Optional[pd.DataFrame]
    cost_usd: float
    latency_s: float
    quality: Optional[float]
    success: bool
    n_rows_in: int = 0
    n_rows_out: int = 0
    trace: List[Dict[str, Any]] = field(default_factory=list)
    error: Optional[str] = None
    quality_error: Optional[str] = None
    quality_raw: Optional[str] = None


def _reward(
    res: ExecResult,
    *,
    wq: float,
    wc: float,
    wt: float,
    cost_scale_hint: float,
    cost_scale_alpha: float = 0.25,
    cost_scale_cap: float = 32.0,
) -> float:
    if not res.success:
        return -1e12

    q = float(res.quality) if res.quality is not None else 0.0
    c = max(0.0, float(res.cost_usd))
    t = max(0.0, float(res.latency_s))

    # mild scaling: validation cost underestimates full cost for per-row tools
    if c > 0.0 and cost_scale_hint > 1.0:
        scale = min(float(cost_scale_hint), float(cost_scale_cap))
        c = c * (scale ** float(cost_scale_alpha))

    return (float(wq) * q) - (float(wc) * math.log1p(c)) - (float(wt) * math.log1p(t))


# =============================================================================
# Code-represented workflow runner
# =============================================================================

def _is_filter_like(input_cols: List[str], output_cols: List[str]) -> bool:
    return list(input_cols) == list(output_cols)


_TRUE = {"true", "t", "yes", "y", "1", "pass", "keep", "ok", "accepted", "accept"}


def _maybe_apply_keep_column(df: pd.DataFrame, *, input_cols: List[str], output_cols: List[str]) -> pd.DataFrame:
    """
    Minimal compatibility fallback for filter-like tasks:
    - If output schema == input schema and df contains a boolean-ish `_keep`,
      apply it, then project to output_cols.
    """
    if not _is_filter_like(input_cols, output_cols):
        return df
    if "_keep" not in df.columns:
        return df

    s = df["_keep"]
    if pd.api.types.is_bool_dtype(s):
        mask = s.fillna(False)
    else:
        mask = s.astype("string").fillna("").str.strip().str.lower().isin(_TRUE)

    out = df[mask].copy()
    if output_cols:
        missing = [c for c in output_cols if c not in out.columns]
        if missing:
            return df
        out = out[output_cols]
    return out


class _WorkflowRunner:
    def __init__(
        self,
        *,
        resource_manager: Any,
        df_validation: pd.DataFrame,
        df_full: pd.DataFrame,
        quality_fn: Optional[Callable[[pd.DataFrame], Tuple[Optional[float], Optional[str], Any]]],
        input_cols: List[str],
        required_output_cols: List[str],
    ) -> None:
        self.rm = resource_manager
        self.df_val = df_validation
        self.df_full = df_full
        self.quality_fn = quality_fn
        self.input_cols = list(input_cols)
        self.out_cols = list(required_output_cols)
        self.tools = _tool_index(resource_manager)

    def tools_prompt(self) -> str:
        return json.dumps(self.tools, ensure_ascii=False, indent=2)

    def run(self, code: str, *, mode: str) -> ExecResult:
        if mode not in ("validation", "full"):
            raise ValueError(f"Unknown mode='{mode}'. Expected 'validation' or 'full'.")

        df0 = self.df_val if mode == "validation" else self.df_full
        df_in = df0.copy()
        n_in = int(len(df_in))

        t0 = time.perf_counter()
        cost_usd = 0.0
        trace: List[Dict[str, Any]] = []

        try:
            wf = _compile_workflow(code)

            tracing_rm = _TracingResourceManager(self.rm, trace)

            with tracing_rm.track_cost() as ct:
                out = wf(df_in, tracing_rm)

            cost_usd = ct.profile().total_cost_usd

            if out is None:
                raise ValueError("workflow returned None")
            if not isinstance(out, pd.DataFrame):
                try:
                    out = pd.DataFrame(out)
                except Exception:
                    raise TypeError("workflow must return a pandas DataFrame (or convertible to one)")

            out = _maybe_apply_keep_column(out, input_cols=self.input_cols, output_cols=self.out_cols)

            # enforce required output columns
            if self.out_cols:
                missing = [c for c in self.out_cols if c not in out.columns]
                if missing:
                    raise KeyError(f"workflow output missing required columns: {missing}")
                out = out[self.out_cols]

            quality = None
            qerr = None
            qraw = None
            if mode == "validation" and self.quality_fn is not None:
                quality, qerr, raw = self.quality_fn(out)
                qraw = None
                try:
                    if raw is not None:
                        qraw = _snip(_safe_json(raw), 400)
                except Exception:
                    qraw = _snip(str(raw), 400)

            return ExecResult(
                df=out,
                cost_usd=cost_usd,
                latency_s=time.perf_counter() - t0,
                quality=quality,
                success=True,
                n_rows_in=n_in,
                n_rows_out=int(len(out)),
                trace=trace,
                quality_error=qerr,
                quality_raw=qraw,
            )

        except Exception as e:
            return ExecResult(
                df=None,
                cost_usd=cost_usd,
                latency_s=time.perf_counter() - t0,
                quality=None,
                success=False,
                n_rows_in=n_in,
                n_rows_out=0,
                trace=trace,
                error=f"{type(e).__name__}: {e}\n{traceback.format_exc()}",
            )


# =============================================================================
# Dump / visualization
# =============================================================================

class _AflowDumper:
    def __init__(self, dump_dir: Optional[str]) -> None:
        self.enabled = bool(dump_dir)
        self.root = Path(dump_dir) if dump_dir else None
        self.run_dir: Optional[Path] = None
        self._prompt_i = 0

    def start(self) -> None:
        if not self.enabled or self.root is None:
            return
        self.run_dir = self.root / f"aflow_{_now_compact()}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "codes").mkdir(parents=True, exist_ok=True)
        (self.run_dir / "prompts").mkdir(parents=True, exist_ok=True)

        (self.run_dir / "nodes.jsonl").write_text("", encoding="utf-8")
        (self.run_dir / "iters.jsonl").write_text("", encoding="utf-8")

    def save_prompt(self, kind: str, text: str) -> None:
        if not self.enabled or self.run_dir is None:
            return
        p = self.run_dir / "prompts" / f"{self._prompt_i:05d}_{kind}.txt"
        self._prompt_i += 1
        p.write_text(text or "", encoding="utf-8")

    def save_code(self, node_id: int, code: str) -> str:
        if not self.enabled or self.run_dir is None:
            return ""
        p = self.run_dir / "codes" / f"{node_id:05d}.py"
        p.write_text(code or "", encoding="utf-8")
        return str(p)

    def append_node(self, rec: Dict[str, Any]) -> None:
        if not self.enabled or self.run_dir is None:
            return
        with (self.run_dir / "nodes.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def append_iter(self, rec: Dict[str, Any]) -> None:
        if not self.enabled or self.run_dir is None:
            return
        with (self.run_dir / "iters.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def append_round(self, rec: Dict[str, Any]) -> None:
        if not self.enabled or self.run_dir is None:
            return
        with (self.run_dir / "iters.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# =============================================================================
# Experience memory — faithfully ported from original AFlow experience_utils.py
# =============================================================================

class _ExperienceStore:
    """Tracks modifications per parent round with prohibition of repeats.

    Mirrors the original AFlow ``ExperienceUtils``:
    - Records whether each modification improved or degraded score.
    - ``format_experience`` lists **all** past modifications for a parent as
      prohibitions (both successes and failures), forcing novel approaches.
    - ``check_modification`` rejects exact-duplicate modification descriptions.
    """

    def __init__(self) -> None:
        # {parent_round: {"score": float,
        #                  "success": {child_round: {"modification": str, "score": float}},
        #                  "failure": {child_round: {"modification": str, "score": float}}}}
        self._data: Dict[int, Dict[str, Any]] = {}

    def record(
        self,
        child_round: int,
        parent_round: int,
        modification: str,
        before_score: float,
        after_score: float,
    ) -> None:
        if parent_round not in self._data:
            self._data[parent_round] = {"score": before_score, "success": {}, "failure": {}}

        entry = {"modification": modification, "score": after_score}
        if after_score > before_score:
            self._data[parent_round]["success"][child_round] = entry
        else:
            self._data[parent_round]["failure"][child_round] = entry

    def format_experience(self, parent_round: int) -> str:
        """Format experience for a parent round — verbatim port of the original."""
        data = self._data.get(parent_round)
        if not data:
            return f"No experience data found for round {parent_round}."

        experience = f"Original Score: {data['score']}\n"
        experience += "These are some conclusions drawn from experience:\n\n"
        for _key, value in data["failure"].items():
            experience += f"-Absolutely prohibit {value['modification']} (Score: {value['score']})\n"
        for _key, value in data["success"].items():
            experience += f"-Absolutely prohibit {value['modification']} \n"
        experience += (
            "\n\nNote: Take into account past failures and avoid repeating the same "
            "mistakes, as these failures indicate that these approaches are ineffective. "
            "You must fundamentally change your way of thinking, rather than simply using "
            "more advanced Python syntax like for, if, else, etc., or modifying the prompt."
        )
        return experience

    def check_modification(self, parent_round: int, modification: str) -> bool:
        """Return False if this exact modification was already tried on parent_round."""
        data = self._data.get(parent_round)
        if not data:
            return True
        for value in data["failure"].values():
            if value["modification"] == modification:
                return False
        for value in data["success"].values():
            if value["modification"] == modification:
                return False
        return True


# =============================================================================
# Convergence checker — faithfully ported from original AFlow convergence_utils.py
# =============================================================================

class _ConvergenceChecker:
    """Detects convergence when top-k average score stabilises.

    Port of the original ``ConvergenceUtils.check_convergence``.
    """

    def __init__(
        self,
        top_k: int = 3,
        z: float = 0,
        consecutive_rounds: int = 5,
    ) -> None:
        self.top_k = top_k
        self.z = z
        self.consecutive_rounds = consecutive_rounds

    def check(
        self, round_scores: Dict[int, List[float]]
    ) -> Tuple[bool, Optional[int], Optional[int]]:
        """Check convergence given {round_num: [scores_per_validation_run]}.

        Returns (converged, convergence_round, final_round).
        """
        if not round_scores:
            return False, None, None

        sorted_rounds = sorted(round_scores.keys())
        avg_scores: List[float] = []
        stds: List[float] = []
        for r in sorted_rounds:
            scores = round_scores[r]
            avg_scores.append(float(np.mean(scores)))
            stds.append(float(np.std(scores)))

        if len(avg_scores) < self.top_k + 1:
            return False, None, None

        convergence_count = 0
        previous_y: Optional[float] = None
        sigma_y_previous: Optional[float] = None

        for i in range(len(avg_scores)):
            top_k_indices = np.argsort(avg_scores[: i + 1])[::-1][: self.top_k]
            top_k_scores = [avg_scores[j] for j in top_k_indices]
            top_k_stds = [stds[j] for j in top_k_indices]

            y_current = float(np.mean(top_k_scores))
            sigma_y_current = float(np.sqrt(np.sum([s ** 2 for s in top_k_stds]) / (self.top_k ** 2)))

            if previous_y is not None and sigma_y_previous is not None:
                delta_y = y_current - previous_y
                sigma_delta_y = float(np.sqrt(sigma_y_current ** 2 + sigma_y_previous ** 2))

                if abs(delta_y) <= self.z * sigma_delta_y:
                    convergence_count += 1
                    if convergence_count >= self.consecutive_rounds:
                        return True, i - self.consecutive_rounds + 1, i
                else:
                    convergence_count = 0

            previous_y = y_current
            sigma_y_previous = sigma_y_current

        return False, None, None


# =============================================================================
# AFlow optimizer — soft mixed probability selection, experience, multi-run eval
# =============================================================================

_MODIFICATION_RE = re.compile(r"<modification>(.*?)</modification>", re.DOTALL)
_CODE_TAG_RE = re.compile(r"<code>(.*?)</code>", re.DOTALL)


class _AFlowOptimizer:
    """AFlow optimizer faithfully porting the original algorithm.

    Selection: soft mixed probability (softmax + uniform) over top-k rounds.
    Experience: prohibition of repeated modifications per parent round.
    Evaluation: ``validation_rounds`` runs per round, mean score.
    Convergence: early stopping when top-k avg score stabilises.
    """

    def __init__(
        self,
        *,
        runner: _WorkflowRunner,
        planner_model: Any,
        instruction: str,
        input_cols: List[str],
        output_cols: List[str],
        max_rounds: int,
        validation_rounds: int,
        sample_k: int,
        temperature: float,
        wq: float,
        wc: float,
        wt: float,
        seed: int,
        cost_scale_hint: float,
        dump_dir: Optional[str],
        alpha: float,
        lambda_: float,
        check_convergence: bool,
        convergence_top_k: int,
        convergence_consecutive: int,
    ) -> None:
        self.runr = runner
        self.lm = planner_model
        self.instruction = instruction
        self.input_cols = list(input_cols)
        self.output_cols = list(output_cols)

        self.max_rounds = int(max_rounds)
        self.validation_rounds = int(validation_rounds)
        self.sample_k = int(sample_k)
        self.temperature = float(temperature)
        self.wq, self.wc, self.wt = float(wq), float(wc), float(wt)
        self.alpha = float(alpha)
        self.lambda_ = float(lambda_)

        self.rng = random.Random(seed)
        self.cost_scale_hint = max(1.0, float(cost_scale_hint))

        self.experience = _ExperienceStore()
        self.convergence: Optional[_ConvergenceChecker] = (
            _ConvergenceChecker(
                top_k=convergence_top_k,
                consecutive_rounds=convergence_consecutive,
            )
            if check_convergence
            else None
        )

        self.dumper = _AflowDumper(dump_dir)
        self.dumper.start()

        # Round state
        self.round_codes: Dict[int, str] = {}
        self.round_scores: Dict[int, List[float]] = {}

        self.planner_calls = 0
        self.planner_cost_usd = 0.0
        self.planner_latency_s = 0.0

        self._filter_like = _is_filter_like(self.input_cols, self.output_cols)
        tool_catalog = self.runr.tools_prompt()

        self._PROMPT_SEED = f"""\
You are an agentic workflow optimizer that generates CODE-REPRESENTED workflows \
optimised through iterative search with validation feedback.

A workflow is a single Python function:
    def workflow(df: pd.DataFrame, rm) -> pd.DataFrame:
that calls tools via:
    tool = rm.get("<TOOL_NAME>")
    out = tool.predict_batch(pd.DataFrame(..., index=df.index))
(or tool.predict(...) / tool(...))

Task:
{instruction}

Input columns (df.columns):
{json.dumps(self.input_cols, ensure_ascii=False)}

Required output columns:
{json.dumps(self.output_cols, ensure_ascii=False)}

TOOL_CATALOG (JSON):
{tool_catalog}

Hard rules:
- Use ONLY tools listed in TOOL_CATALOG (exact names).
- No imports. No files. No network. No subprocess. No eval/exec.
- Use pandas vectorized ops; DO NOT loop per-row for LLM calls.
- If this is filter-like (input schema == output schema), filter rows and return the same columns.
  Prefer producing boolean column `_keep` then returning df[df["_keep"]].

Tool calling contract (STRICT — mis-use causes immediate crash):
- When calling ``tool.predict_batch(in_df)`` you MUST pass a DataFrame
  whose columns are EXACTLY the tool's ``inputs`` list (in TOOL_CATALOG).
  Missing one of those columns raises ``KeyError`` inside the tool.
- Example: for a tool with ``inputs: ["text", "labels"]`` you must build
  ``pd.DataFrame({{"text": ..., "labels": ...}}, index=df.index)`` — do NOT
  pass the raw user df, and do NOT forget the ``labels`` (or any other)
  required key. Fabricate the required column from available data.
- If a tool's input key is missing from the user df, construct it
  explicitly; never assume the raw df already has the tool's schema.
- When building a result column, assign a single Series, not a full
  DataFrame:  ``df["score"] = tool_out["score"]`` is correct,
  ``df["score"] = tool_out`` is NOT (pandas will raise "Cannot set a
  DataFrame with multiple columns to the single column").

Efficiency goals (important):
- Prefer cheaper/specialized tools when possible; avoid unnecessary LLM tools.
- Minimize the number of per-row LLM calls; try a proxy classifier first, then a small LLM only when needed.
- Assume full dataset is much larger than validation; plans that call an LLM per-row will scale poorly.

Output a complete Python function named `workflow(df, rm)`.
"""

        self._PROMPT_MUTATE = """\
You are optimising a data-processing workflow function.
Referring to the given workflow code, which scored {SCORE:.4f} on validation data, \
please reconstruct and optimise it.

{EXPERIENCE}

CURRENT_WORKFLOW_CODE:
{CUR}

{LOG}

First, provide optimisation ideas. \
**Only one detail point can be modified at a time**, and no more than 5 lines of code \
may be changed per modification — extensive modifications are strictly prohibited \
to maintain project focus!

Include your single modification description in <modification>xxx</modification> tags.
Then include the complete new workflow code in <code>xxx</code> tags.
**Under no circumstances should the workflow return None.**
"""

    # ------------------------------------------------------------------
    # LLM call
    # ------------------------------------------------------------------

    def _planner_call(self, prompt: str, *, kind: str) -> str:
        t0 = time.perf_counter()
        self.dumper.save_prompt(kind, prompt)
        with self.runr.rm.track_cost() as ct:
            txt = _call_planner(self.lm, prompt, temperature=self.temperature)
        self.planner_calls += 1
        self.planner_latency_s += time.perf_counter() - t0
        self.planner_cost_usd += ct.profile().total_cost_usd
        return txt

    # ------------------------------------------------------------------
    # Selection — soft mixed probability (port of DataUtils)
    # ------------------------------------------------------------------

    def _get_top_rounds(self) -> List[Dict[str, Any]]:
        """Get top ``sample_k`` rounds by mean score, always including round 1."""
        if not self.round_scores:
            return []

        round_means: Dict[int, float] = {}
        for r, scores in self.round_scores.items():
            round_means[r] = float(np.mean(scores))

        sorted_rounds = sorted(round_means.items(), key=lambda x: x[1], reverse=True)

        unique: List[Dict[str, Any]] = []
        for r, score in sorted_rounds:
            unique.append({"round": r, "score": score})
            if len(unique) >= self.sample_k:
                break

        # Ensure round 1 is always in the pool (exploration anchor)
        result: List[Dict[str, Any]] = []
        r1_entry: Optional[Dict[str, Any]] = None
        for item in unique:
            if item["round"] == 1:
                r1_entry = item
            else:
                result.append(item)
        if r1_entry:
            result.insert(0, r1_entry)
        elif 1 in round_means:
            result.insert(0, {"round": 1, "score": round_means[1]})

        return result[: self.sample_k]

    def _select_round(self, items: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Select a parent round using soft mixed probability."""
        if not items:
            raise ValueError("Item list is empty.")

        sorted_items = sorted(items, key=lambda x: x["score"], reverse=True)
        scores = np.array([item["score"] for item in sorted_items], dtype=np.float64)

        n = len(scores)
        uniform_prob = np.full(n, 1.0 / n, dtype=np.float64)

        max_score = np.max(scores)
        shifted = scores - max_score
        exp_weights = np.exp(self.alpha * shifted)
        sum_exp = float(np.sum(exp_weights))
        if sum_exp == 0:
            score_prob = uniform_prob.copy()
        else:
            score_prob = exp_weights / sum_exp

        mixed_prob = self.lambda_ * uniform_prob + (1 - self.lambda_) * score_prob
        total = float(np.sum(mixed_prob))
        if not np.isclose(total, 1.0):
            mixed_prob = mixed_prob / total

        idx = int(np.random.choice(len(sorted_items), p=mixed_prob))
        logger.debug(
            "[AFLOW] selection: probs=%s, selected_round=%d",
            mixed_prob.tolist(),
            sorted_items[idx]["round"],
        )
        return sorted_items[idx]

    # ------------------------------------------------------------------
    # Evaluation — multi-run (port of EvaluationUtils)
    # ------------------------------------------------------------------

    def _evaluate_round(self, code: str, round_num: int) -> float:
        """Evaluate code ``validation_rounds`` times, return mean reward."""
        scores: List[float] = []
        # Free GPU memory between MCTS rounds. AFlow's exploration loads
        # many heterogeneous resources (SigLIP, DeBERTa, GLiNER, CLIP,
        # BLIP, etc.); without an explicit cache flush each round piles
        # new tensors on top of the last, and a 20-round MCTS reliably
        # OOMs on a single 24GB GPU.
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        for run_i in range(self.validation_rounds):
            res = self.runr.run(code, mode="validation")
            v = _reward(
                res,
                wq=self.wq,
                wc=self.wc,
                wt=self.wt,
                cost_scale_hint=self.cost_scale_hint,
            )
            scores.append(v)

            self.dumper.append_node(
                {
                    "round": round_num,
                    "run": run_i,
                    "v": v,
                    "quality": res.quality,
                    "cost_usd": res.cost_usd,
                    "latency_s": res.latency_s,
                    "success": res.success,
                    "rows_in": res.n_rows_in,
                    "rows_out": res.n_rows_out,
                    "error": _snip(res.error, 800),
                    "quality_error": _snip(res.quality_error, 800),
                }
            )

        self.round_scores[round_num] = scores
        avg = float(np.mean(scores))
        logger.info(
            "[AFLOW] round %d: avg_score=%.4f (std=%.4f, n=%d)",
            round_num,
            avg,
            float(np.std(scores)),
            len(scores),
        )
        return avg

    # ------------------------------------------------------------------
    # Expansion — experience-guided modification (port of Optimizer._optimize_graph)
    # ------------------------------------------------------------------

    def _build_log_summary(self, round_num: int) -> str:
        """Build a short log of recent validation results for the prompt."""
        scores = self.round_scores.get(round_num, [])
        if not scores:
            return ""
        avg = float(np.mean(scores))
        return (
            f"Validation results for round {round_num}: "
            f"avg_score={avg:.4f}, runs={len(scores)}, scores={[round(s, 4) for s in scores]}"
        )

    def _generate_modification(
        self, parent_round: int, parent_code: str, parent_score: float
    ) -> Tuple[str, str]:
        """Generate a new workflow modification, respecting experience prohibitions.

        Returns (modification_description, new_code).
        """
        experience_text = self.experience.format_experience(parent_round)
        log_text = self._build_log_summary(parent_round)

        max_retries = 5
        for _attempt in range(max_retries):
            prompt = self._PROMPT_SEED + "\n\n" + self._PROMPT_MUTATE.format(
                SCORE=parent_score,
                EXPERIENCE=experience_text,
                CUR=parent_code,
                LOG=log_text,
            )
            raw = self._planner_call(prompt, kind="mutate")

            modification = self._extract_modification(raw)
            code = self._extract_code_from_response(raw)

            if not modification:
                modification = "unspecified modification"
            if not code:
                continue

            if self.experience.check_modification(parent_round, modification):
                return modification, code

            logger.debug(
                "[AFLOW] modification rejected (already tried): %s",
                _snip(modification, 200),
            )

        # Fallback: return parent code unchanged
        return "fallback (no valid modification generated)", parent_code

    @staticmethod
    def _extract_modification(text: str) -> str:
        m = _MODIFICATION_RE.search(text or "")
        return m.group(1).strip() if m else ""

    @staticmethod
    def _extract_code_from_response(text: str) -> str:
        # Try <code>...</code> tags first
        m = _CODE_TAG_RE.search(text or "")
        if m:
            return _extract_code(m.group(1).strip())
        # Fallback to generic code extraction
        return _extract_code(text or "")

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self) -> Tuple[str, float]:
        """Run the optimisation loop. Returns (best_code, best_score)."""

        # Round 1: initial workflow
        init_raw = self._planner_call(self._PROMPT_SEED, kind="init")
        init_code = _extract_code(init_raw) if init_raw else ""
        if not init_code:
            init_code = "def workflow(df, rm):\n    return df\n"

        self.round_codes[1] = init_code
        self.dumper.save_code(1, init_code)

        avg_score_1 = self._evaluate_round(init_code, round_num=1)

        best_round = 1
        best_score = avg_score_1
        best_code = init_code

        # Optimisation rounds
        for opt_round in range(2, self.max_rounds + 2):
            # Selection
            top_rounds = self._get_top_rounds()
            if not top_rounds:
                break
            selected = self._select_round(top_rounds)
            parent_round = selected["round"]
            parent_code = self.round_codes[parent_round]
            parent_score = selected["score"]

            # Expansion (experience-guided)
            modification, new_code = self._generate_modification(
                parent_round, parent_code, parent_score
            )

            self.round_codes[opt_round] = new_code
            self.dumper.save_code(opt_round, new_code)

            # Evaluation (multi-run)
            avg_score = self._evaluate_round(new_code, round_num=opt_round)

            # Experience backpropagation
            self.experience.record(
                child_round=opt_round,
                parent_round=parent_round,
                modification=modification,
                before_score=parent_score,
                after_score=avg_score,
            )

            self.dumper.append_round(
                {
                    "round": opt_round,
                    "parent_round": parent_round,
                    "modification": _snip(modification, 300),
                    "avg_score": avg_score,
                    "parent_score": parent_score,
                    "improved": avg_score > parent_score,
                    "best_round": best_round,
                    "best_score": best_score,
                }
            )

            if avg_score > best_score:
                best_score = avg_score
                best_round = opt_round
                best_code = new_code
                logger.info(
                    "[AFLOW] new best: round=%d score=%.4f modification=%s",
                    opt_round,
                    best_score,
                    _snip(modification, 200),
                )

            # Convergence check
            if self.convergence:
                converged, conv_round, final_round = self.convergence.check(
                    self.round_scores
                )
                if converged:
                    logger.info(
                        "[AFLOW] convergence detected at round %d (final=%d)",
                        conv_round,
                        final_round,
                    )
                    break

        logger.info(
            "[AFLOW] done: best_round=%d best_score=%.4f planner_calls=%d "
            "planner_cost=%.6f planner_latency=%.3fs",
            best_round,
            best_score,
            self.planner_calls,
            self.planner_cost_usd,
            self.planner_latency_s,
        )

        return best_code, best_score


# =============================================================================
# Public entry point
# =============================================================================

def _resolve_planner_lm(config: Any, resource_manager: Any) -> Any:
    """
    Resolve the planner LLM adapter from config.
    Prefer config.logical.planning_model, then config.physical.planning_lm.
    """
    logical = getattr(config, "logical", None)
    physical = getattr(config, "physical", None)

    candidates = []
    if logical is not None:
        candidates.append(getattr(logical, "planning_model", None))
    if physical is not None:
        candidates.append(getattr(physical, "planning_lm", None))

    for pm in candidates:
        if pm is not None:
            return pm

    raise ValueError(
        "AFlow requires a planner LLM. Set config.logical.planning_model "
        "or config.physical.planning_lm."
    )


def _resolve_weights(config: Any) -> Tuple[float, float, float]:
    physical = getattr(config, "physical", None)
    if physical is None:
        return 1.0, 0.4, 0.3

    w = getattr(physical, "weights", None)
    if isinstance(w, (list, tuple)) and len(w) == 3:
        try:
            return float(w[0]), float(w[1]), float(w[2])
        except Exception:
            pass

    # PhysicalConfig.w_* defaults to None (resolved via profile in
    # effective_weights). Prefer that helper when present; otherwise
    # fall back to hard-coded defaults and guard against None-valued
    # attributes (``getattr`` returns None for existing-but-None attrs,
    # so a raw ``float(None)`` blows up).
    eff = getattr(physical, "effective_weights", None)
    if callable(eff):
        try:
            wq, wc, wt = eff()
            return float(wq), float(wc), float(wt)
        except Exception:
            pass

    def _coerce(obj: Any, attr: str, default: float) -> float:
        v = getattr(obj, attr, default)
        return float(v) if v is not None else default

    wq = _coerce(physical, "w_quality", 1.0)
    wc = _coerce(physical, "w_cost", 0.4)
    wt = _coerce(physical, "w_latency", 0.3)
    return wq, wc, wt


def _resolve_evaluator(config: Any) -> Any:
    physical = getattr(config, "physical", None)
    if physical is None:
        return None
    return getattr(physical, "quality_evaluator", None) or getattr(physical, "evaluator", None)


def _resolve_dump_dir(config: Any) -> Optional[str]:
    """
    Enable dumps by setting:
      - config.common.aflow_dump_dir = "/path/to/dumps"
    or environment variable:
      - CADENZA_AFLOW_DUMP_DIR
    """
    common = getattr(config, "common", None)
    if common is not None:
        v = getattr(common, "aflow_dump_dir", None)
        if isinstance(v, str) and v.strip():
            return v.strip()
    env = os.environ.get("CADENZA_AFLOW_DUMP_DIR", "").strip()
    return env or None


def run_aflow_pipeline(
    *,
    user_instruction: str,
    input_cols: List[str],
    output_cols: List[str],
    df: pd.DataFrame,
    validation_data: Optional[pd.DataFrame] = None,
    ground_truth_data: Optional[pd.DataFrame] = None,
    config: Any,
    resource_manager: Any,
    return_state: bool = False,
) -> "pd.DataFrame | Tuple[pd.DataFrame, Dict[str, Any]]":
    """
    Entry point for the AFlow baseline planner.

    Uses MCTS to search over code-represented workflows (Python functions
    that call tools via ResourceManager), optimizing a combined
    quality/cost/latency reward.

    Args:
        user_instruction: Natural language task description.
        input_cols:       Input DataFrame column names.
        output_cols:      Required output DataFrame column names.
        df:               Full input DataFrame.
        validation_data:  Optional validation subset (defaults to df).
        ground_truth_data: Optional ground truth for quality evaluation.
        config:           CadenzaConfig (or duck-typed equivalent).
        resource_manager: ResourceManager instance.

    Returns:
        Result DataFrame.
    """
    df_val = validation_data if validation_data is not None and not validation_data.empty else df
    df_full = df

    common = getattr(config, "common", None)

    planner_lm = _resolve_planner_lm(config, resource_manager)

    qe = _resolve_evaluator(config)

    quality_fn = None
    if qe is None:
        logger.warning("[AFLOW] quality disabled: evaluator is None")
    elif ground_truth_data is None:
        logger.warning("[AFLOW] quality disabled: ground_truth_data is None (quality will appear as 0/None)")
    else:
        def quality_fn_impl(out_df: pd.DataFrame) -> Tuple[Optional[float], Optional[str], Any]:
            q, qerr, raw = _compute_quality(qe, out_df, df_val, ground_truth_data)
            return q, qerr, raw
        quality_fn = quality_fn_impl

    runner = _WorkflowRunner(
        resource_manager=resource_manager,
        df_validation=df_val,
        df_full=df_full,
        quality_fn=quality_fn,
        input_cols=input_cols,
        required_output_cols=output_cols,
    )

    # knobs — aligned with original AFlow parameters
    max_rounds = int(getattr(common, "aflow_max_rounds", 20)) if common is not None else 20
    validation_rounds = int(getattr(common, "aflow_validation_rounds", 5)) if common is not None else 5
    sample_k = int(getattr(common, "aflow_sample_k", 3)) if common is not None else 3
    seed = int(getattr(common, "aflow_seed", 7)) if common is not None else 7
    temperature = float(getattr(common, "aflow_temperature", 0.2)) if common is not None else 0.2
    alpha = float(getattr(common, "aflow_alpha", 0.2)) if common is not None else 0.2
    lambda_ = float(getattr(common, "aflow_lambda", 0.3)) if common is not None else 0.3
    check_convergence = bool(getattr(common, "aflow_check_convergence", True)) if common is not None else True
    convergence_top_k = int(getattr(common, "aflow_convergence_top_k", 3)) if common is not None else 3
    convergence_consecutive = int(getattr(common, "aflow_convergence_consecutive", 5)) if common is not None else 5

    wq, wc, wt = _resolve_weights(config)

    dump_dir = _resolve_dump_dir(config)

    cost_scale_hint = float(max(1, len(df_full))) / float(max(1, len(df_val)))

    logger.info(
        "[AFLOW] start(code): val_rows=%d full_rows=%d tools=%d filter_like=%s cost_scale_hint=%.2f dump_dir=%s",
        len(df_val),
        len(df_full),
        len(runner.tools),
        str(_is_filter_like(input_cols, output_cols)),
        cost_scale_hint,
        dump_dir or "",
    )
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug("[AFLOW] tool catalog:\n%s", runner.tools_prompt())

    optimizer = _AFlowOptimizer(
        runner=runner,
        planner_model=planner_lm,
        instruction=user_instruction,
        input_cols=input_cols,
        output_cols=output_cols,
        max_rounds=max_rounds,
        validation_rounds=validation_rounds,
        sample_k=sample_k,
        temperature=temperature,
        wq=wq,
        wc=wc,
        wt=wt,
        seed=seed,
        cost_scale_hint=cost_scale_hint,
        dump_dir=dump_dir,
        alpha=alpha,
        lambda_=lambda_,
        check_convergence=check_convergence,
        convergence_top_k=convergence_top_k,
        convergence_consecutive=convergence_consecutive,
    )

    best_code, best_score = optimizer.run()

    logger.info("[AFLOW] best code:\n%s", best_code)

    # full execution
    full_res = runner.run(best_code, mode="full")
    if full_res.df is None:
        logger.warning("[AFLOW] full execution failed. Returning empty. error=%s", _snip(full_res.error, 2000))
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("[AFLOW] best code (failed full):\n%s", best_code)
        return df_full.iloc[:0].copy()

    logger.info(
        "[AFLOW] full result: rows=%d->%d cost=%.6f latency=%.3f best_score=%.4f",
        full_res.n_rows_in,
        full_res.n_rows_out,
        full_res.cost_usd,
        full_res.latency_s,
        best_score,
    )

    result_df = full_res.df
    if output_cols:
        missing = [c for c in output_cols if c not in result_df.columns]
        if missing:
            logger.warning("[AFLOW] missing required output cols=%s. Returning empty.", missing)
            result_df = df_full.iloc[:0].copy()
        else:
            result_df = result_df[output_cols]

    if return_state:
        state_info = {
            "best_code": best_code,
            "best_score": best_score,
            "total_cost": full_res.cost_usd,
            "total_latency": full_res.latency_s,
            "dump_dir": dump_dir,
        }
        return result_df, state_info
    return result_df
