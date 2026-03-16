"""cadenza.resource.inspector — visualize a ResourceManager's state.

Usage::

    from cadenza.resource import ResourceManager
    from cadenza.resource.inspector import show

    rm = ResourceManager(...)
    show(rm)

Or from the command line (with a configured ResourceManager)::

    python -m cadenza.resource.inspector
"""
from __future__ import annotations

import ast
import os
import sys
from collections import defaultdict
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    from cadenza.resource.resource_manager import ResourceManager


# ---------------------------------------------------------------------------
# ANSI helpers
# ---------------------------------------------------------------------------

_USE_COLOR = sys.stdout.isatty()


def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _USE_COLOR else text


def _bold(t: str) -> str:    return _c("1", t)
def _dim(t: str) -> str:     return _c("2", t)
def _gray(t: str) -> str:    return _c("90", t)
def _green(t: str) -> str:   return _c("32", t)
def _yellow(t: str) -> str:  return _c("33", t)
def _cyan(t: str) -> str:    return _c("36", t)
def _blue(t: str) -> str:    return _c("34", t)
def _magenta(t: str) -> str: return _c("35", t)
def _red(t: str) -> str:     return _c("31", t)


# ---------------------------------------------------------------------------
# Resource info helpers
# ---------------------------------------------------------------------------

def _type_label(resource) -> str:
    from cadenza.resource.bridges import EmbeddingAdapterResource, LLMAdapterResource
    if isinstance(resource, LLMAdapterResource):
        return _cyan("LLM")
    if isinstance(resource, EmbeddingAdapterResource):
        return _blue("Emb")
    return _yellow("Tool")


def _model_label(resource) -> str:
    if hasattr(resource, "_adapter"):
        adapter = resource._adapter
        if hasattr(adapter, "model"):
            return str(adapter.model)
    return type(resource).__name__


def _status_label(resource) -> str:
    if hasattr(resource, "_adapter"):
        return _dim("api")
    if getattr(resource, "_is_initialized", False):
        return _green("loaded")
    return _gray("idle")


def _is_api(resource) -> bool:
    from cadenza.resource.bridges import EmbeddingAdapterResource, LLMAdapterResource
    return isinstance(resource, (LLMAdapterResource, EmbeddingAdapterResource))


# ---------------------------------------------------------------------------
# Tree-printing helpers
# ---------------------------------------------------------------------------

def _tree_row(indent: str, is_last: bool, label: str) -> str:
    branch = "└─ " if is_last else "├─ "
    return f"{indent}{_gray(branch)}{label}"


# ---------------------------------------------------------------------------
# Main show() function
# ---------------------------------------------------------------------------

def show(rm: "ResourceManager", *, file=None, color: Optional[bool] = None) -> None:
    """Pretty-print the state of a ResourceManager.

    Args:
        rm:    The ResourceManager instance to inspect.
        file:  Output stream. Defaults to sys.stdout.
        color: Force ANSI color on/off. If None, auto-detects from TTY.
    """
    global _USE_COLOR
    if color is not None:
        _USE_COLOR = color

    if file is None:
        file = sys.stdout

    def p(*args, **kwargs):
        kwargs.setdefault("file", file)
        print(*args, **kwargs)

    registry = rm._registry          # Dict[str, BaseResource]
    roles    = rm._roles             # Dict[str, str]  spec → reg-key

    W = 74

    # ── Header ──────────────────────────────────────────────────────────────
    p()
    p(_bold("  cadenza resource inspector"))
    p(_gray("  " + "─" * W))

    # ── Section 1: Resources ─────────────────────────────────────────────────
    api_entries: List[Tuple[str, object]]  = []
    tool_entries: List[Tuple[str, object]] = []

    for name, res in registry.items():
        if _is_api(res):
            api_entries.append((name, res))
        else:
            tool_entries.append((name, res))

    total = len(registry)
    p()
    p(_bold(f"  Resources") + _dim(f"  {total} registered"))
    p()

    # --- API Adapters --------------------------------------------------------
    if api_entries:
        p(f"  {_gray('┌')} {_bold('API Adapters')}  {_dim(str(len(api_entries)))}")
        for i, (name, res) in enumerate(api_entries):
            is_last = (i == len(api_entries) - 1) and not tool_entries
            branch = _gray("└  ") if is_last else _gray("├  ")
            typ    = _type_label(res)
            model  = _model_label(res)
            p(f"  {branch}{_bold(name):<36} {typ}  {_dim(model)}")
        if tool_entries:
            p(f"  {_gray('│')}")

    # --- Local Tools grouped by category ------------------------------------
    if tool_entries:
        # Group by first path segment (category)
        by_cat: Dict[str, List[Tuple[str, object]]] = defaultdict(list)
        uncategorized: List[Tuple[str, object]] = []
        for name, res in tool_entries:
            parts = name.split("/")
            if len(parts) >= 3:
                by_cat[parts[0]].append((name, res))
            else:
                uncategorized.append((name, res))

        cats = sorted(by_cat)
        prefix_outer = "└" if not api_entries else "├"
        p(f"  {_gray(prefix_outer)} {_bold('Local Tools')}  {_dim(str(len(tool_entries)))}")

        all_groups = list(cats) + (["__uncategorized__"] if uncategorized else [])
        for gi, cat_key in enumerate(all_groups):
            g_last = gi == len(all_groups) - 1
            g_branch = "   └─ " if g_last else "   ├─ "

            if cat_key == "__uncategorized__":
                entries = uncategorized
                p(f"  {_gray(g_branch)}{_dim('(uncategorized)')}")
            else:
                entries = by_cat[cat_key]
                p(f"  {_gray(g_branch)}{_magenta(cat_key)}  {_dim(str(len(entries)))}")

            sub_indent = "         " if g_last else "   │     "
            for ei, (name, res) in enumerate(sorted(entries)):
                e_last  = ei == len(entries) - 1
                e_branch = "└─ " if e_last else "├─ "
                parts = name.split("/")
                short = "/".join(parts[1:]) if len(parts) >= 3 else name
                status = _status_label(res)
                model  = _model_label(res)
                p(f"  {_gray(sub_indent + e_branch)}{short:<32} {status}  {_dim(model)}")

        if uncategorized and not cats:
            pass  # already printed above

    p()
    p(_gray("  " + "─" * W))

    # ── Section 2: TaskSpec Assignments ──────────────────────────────────────
    ts_roles     = {k: v for k, v in roles.items() if not k.startswith("role::")}
    legacy_roles = {k: v for k, v in roles.items() if k.startswith("role::")}

    # Build fallback awareness: which specs are reachable via fallback from _TASK_FALLBACK
    _TASK_FALLBACK = getattr(rm, "_TASK_FALLBACK", {})
    fallback_targets: Dict[str, str] = {}  # spec_str → "source spec that falls back here"
    for src, candidates in _TASK_FALLBACK.items():
        for fb_spec in candidates:
            fb_key = str(fb_spec)
            if fb_key not in fallback_targets:
                fallback_targets[fb_key] = src

    p()
    p(_bold(f"  TaskSpec Assignments") + _dim(f"  {len(ts_roles)} explicit"))
    p()

    if not ts_roles:
        p(_dim("    (none)"))
    else:
        # Tree: category → task → [(variant, resource_name)]
        tree: Dict[str, Dict[str, List[Tuple[str, str]]]] = defaultdict(lambda: defaultdict(list))
        for spec_str, res_name in ts_roles.items():
            parts = spec_str.split("/")
            if len(parts) == 3:
                cat, task, variant = parts
                tree[cat][task].append((variant, res_name))
            else:
                tree["?"]["?"].append((spec_str, res_name))

        cats = sorted(tree)
        for ci, cat in enumerate(cats):
            c_last = ci == len(cats) - 1
            c_branch = "└─ " if c_last else "├─ "
            p(f"  {_gray(c_branch)}{_magenta(cat)}")

            tasks = sorted(tree[cat])
            for ti, task in enumerate(tasks):
                t_last = ti == len(tasks) - 1
                t_indent = "     " if c_last else "  │  "
                t_branch = "└─ " if t_last else "├─ "
                p(f"  {_gray(t_indent + t_branch)}{_cyan(task)}")

                variants = sorted(tree[cat][task])
                for vi, (variant, res_name) in enumerate(variants):
                    v_last   = vi == len(variants) - 1
                    v_indent = (t_indent + ("     " if t_last else "│    "))
                    v_branch = "└─ " if v_last else "├─ "

                    # Annotate if this spec is also a fallback destination
                    spec_str = f"{cat}/{task}/{variant}"
                    fb_note = ""
                    if spec_str in fallback_targets:
                        fb_note = _dim(f"  ← fallback from {fallback_targets[spec_str]}")

                    p(f"  {_gray(v_indent + v_branch)}"
                      f"{variant:<14}  →  {_bold(res_name)}{fb_note}")

    # ── Section 3: Legacy Roles (collapsed) ──────────────────────────────────
    if legacy_roles:
        p()
        p(_dim(f"  Legacy role:: aliases  ({len(legacy_roles)})"))
        for role, res_name in sorted(legacy_roles.items()):
            p(f"  {_gray('·')} {_dim(role):<26}  →  {_dim(res_name)}")

    # ── Section 4: Fallback Chains ───────────────────────────────────────────
    if _TASK_FALLBACK:
        ts_fallbacks = {k: v for k, v in _TASK_FALLBACK.items()
                        if not k.startswith("role::")}
        if ts_fallbacks:
            p()
            p(_bold("  Fallback Chains"))
            for src_str, candidates in sorted(ts_fallbacks.items()):
                chain = " → ".join([src_str] + [str(c) for c in candidates] + ["KeyError"])
                p(f"  {_gray('·')} {_dim(chain)}")

    p()
    p(_gray("  " + "─" * W))
    p()


# ---------------------------------------------------------------------------
# Static scan (no model imports) — used by __main__ without a live RM
# ---------------------------------------------------------------------------

def _ast_dotted_path(node: ast.expr) -> Optional[str]:
    """AST → dotted string. e.g. TokenClassification.NER.default → that string."""
    parts: List[str] = []
    n = node
    while isinstance(n, ast.Attribute):
        parts.append(n.attr)
        n = n.value
    if isinstance(n, ast.Name):
        parts.append(n.id)
    parts.reverse()
    return ".".join(parts) if len(parts) >= 2 else None


def _resolve_dotted(dotted: str, tasks_mod) -> Optional[str]:
    """Resolve 'TokenClassification.NER.default' → actual TaskSpec str via tasks module."""
    obj = tasks_mod
    try:
        for part in dotted.split("."):
            obj = getattr(obj, part)
        # obj should now be a TaskSpec — call str() to get "category/task/variant"
        return str(obj)
    except AttributeError:
        return None


def _scan_tools_dir(tools_dir: str, tasks_mod) -> List[Dict]:
    """Parse tool files with AST; resolve TaskSpec strings via tasks module.

    tasks_mod is cadenza.resource.tasks — lightweight, no ML deps.
    Returns list of dicts: {file, class_name, specs: List[str]}
    where each spec is a resolved "category/task/variant" string.
    """
    results = []
    for fname in sorted(os.listdir(tools_dir)):
        if not fname.endswith(".py") or fname == "__init__.py":
            continue
        fpath = os.path.join(tools_dir, fname)
        try:
            src = open(fpath, encoding="utf-8").read()
            tree = ast.parse(src)
        except Exception:
            continue

        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            cls_name = node.name
            specs: List[str] = []

            for item in ast.walk(node):
                # task_spec = SomeCategory.Sub.variant
                if isinstance(item, ast.Assign):
                    for tgt in item.targets:
                        if isinstance(tgt, ast.Name) and tgt.id == "task_spec":
                            dotted = _ast_dotted_path(item.value)
                            if dotted:
                                resolved = _resolve_dotted(dotted, tasks_mod)
                                specs.append(resolved or dotted)

                # get_variants() return dict — keys are TaskSpec expressions
                if isinstance(item, ast.FunctionDef) and item.name == "get_variants":
                    for sub in ast.walk(item):
                        if isinstance(sub, ast.Dict):
                            for k in sub.keys:
                                if k is not None:
                                    dotted = _ast_dotted_path(k)
                                    if dotted:
                                        resolved = _resolve_dotted(dotted, tasks_mod)
                                        specs.append(resolved or dotted)

            if specs:
                results.append({"file": fname, "class_name": cls_name, "specs": specs})
    return results


def _show_static(tools_dir: Optional[str] = None, file=None) -> None:
    """Print available tools by statically scanning the tools/ directory.

    Imports cadenza.resource.tasks (lightweight — only dataclasses) to resolve
    actual TaskSpec strings. Does NOT import any tool module itself.
    """
    import importlib
    tasks_mod = importlib.import_module("cadenza.resource.tasks")

    if file is None:
        file = sys.stdout
    if tools_dir is None:
        tools_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools")

    def p(*args, **kwargs):
        kwargs.setdefault("file", file)
        print(*args, **kwargs)

    tools = _scan_tools_dir(tools_dir, tasks_mod)

    # Group by category (first path segment of "category/task/variant")
    # then by task (second segment)
    # tree: {category: {task: [(variant, class_name)]}}
    tree: Dict[str, Dict[str, List[Tuple[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for t in tools:
        for spec_str in t["specs"]:
            parts = spec_str.split("/")
            if len(parts) == 3:
                cat, task, variant = parts
            else:
                cat, task, variant = spec_str, "?", "?"
            tree[cat][task].append((variant, t["class_name"]))

    total_specs = sum(len(t["specs"]) for t in tools)
    W = 74
    p()
    p(_bold("  cadenza resource inspector") + _dim("  (static — no RM)"))
    p(_gray("  " + "─" * W))
    p()
    p(_bold("  Local Tools") + _dim(f"  {len(tools)} classes  ·  {total_specs} TaskSpecs"))
    p()

    cats = sorted(tree)
    for ci, cat in enumerate(cats):
        c_last = ci == len(cats) - 1
        c_branch = "└─ " if c_last else "├─ "
        p(f"  {_gray(c_branch)}{_magenta(cat)}")

        tasks_in_cat = sorted(tree[cat])
        for ti, task in enumerate(tasks_in_cat):
            t_last = ti == len(tasks_in_cat) - 1
            t_indent = "     " if c_last else "  │  "
            t_branch = "└─ " if t_last else "├─ "
            p(f"  {_gray(t_indent + t_branch)}{_cyan(task)}")

            variants = sorted(tree[cat][task])
            v_indent = t_indent + ("     " if t_last else "│    ")
            for vi, (variant, cls_name) in enumerate(variants):
                v_last = vi == len(variants) - 1
                v_branch = "└─ " if v_last else "├─ "
                p(f"  {_gray(v_indent + v_branch)}"
                  f"{variant:<20} {_dim(cls_name)}")

    p()
    p(_gray("  " + "─" * W))
    p()


# ---------------------------------------------------------------------------
# __main__ entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from cadenza.resource.resource_manager import CADENZA_RESOURCE_MANAGER, ResourceManager

    if CADENZA_RESOURCE_MANAGER is not None:
        show(CADENZA_RESOURCE_MANAGER)
    else:
        # No global RM: scan tool files via AST (no heavy imports triggered).
        _show_static()
