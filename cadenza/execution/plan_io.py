"""
execution/plan_io.py
────────────────────
Dump and load plan bundles for debugging and reproducibility.

A plan bundle is a JSON file containing:
  - instruction: the user instruction
  - table_schemas: {table_name: [col1, col2, ...]}
  - plan: the full Plan JSON
  - data_path: (optional) path to input data file

Usage:
    # Dump
    dump_plan("debug.json", plan, instruction, table_schemas, data_path="data.csv")

    # Load
    bundle = load_plan("debug.json")
    plan = bundle["plan"]  # Plan object

    # Execute
    result = engine.execute(plan, {"input": df})
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from cadenza.common.logical import Plan

logger = logging.getLogger(__name__)


def dump_plan(
    path: str | Path,
    plan: Plan,
    instruction: str = "",
    table_schemas: Optional[Dict[str, List[str]]] = None,
    data_path: Optional[str] = None,
) -> None:
    """Save a plan bundle to a JSON file."""
    bundle = {
        "instruction": instruction,
        "table_schemas": table_schemas or {},
        "plan": json.loads(plan.to_json()),
    }
    if data_path:
        bundle["data_path"] = str(data_path)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Plans frequently contain non-ASCII characters (curly quotes, arrows,
    # unicode ellipsis from planner prose). Open in utf-8 so ensure_ascii=False
    # actually survives the file write.
    with open(path, "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2, ensure_ascii=False)
    logger.info("[plan_io] Dumped plan to %s", path)


def load_plan(path: str | Path) -> Dict[str, Any]:
    """Load a plan bundle from a JSON file.

    Returns:
        dict with keys: "plan" (Plan object), "instruction" (str),
        "table_schemas" (dict), "data_path" (str or None)
    """
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        bundle = json.load(f)

    plan = Plan.model_validate(bundle["plan"])

    return {
        "plan": plan,
        "instruction": bundle.get("instruction", ""),
        "table_schemas": bundle.get("table_schemas", {}),
        "data_path": bundle.get("data_path"),
    }
