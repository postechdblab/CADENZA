"""Tests for plan_io dump/load."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from cadenza.common.logical import (
    CatalogNode, FilterNode, Plan, ScanNode, TuneSpec,
)
from cadenza.execution.plan_io import dump_plan, load_plan


def _make_plan():
    return Plan(nodes=[
        ScanNode(id="n0", table="input"),
        CatalogNode(
            id="n1", name="OpTextRelevance", input="n0",
            params={"input": {"col": "text"}, "query": "battery"},
            output_prefix="rel_",
        ),
        FilterNode(id="n2", input="n1", where={"fn": "eq", "args": [{"col": "rel_relevant"}, True]}),
    ], output="n2")


def test_dump_and_load_roundtrip():
    plan = _make_plan()
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "test_plan.json"
        dump_plan(
            path, plan,
            instruction="keep battery reviews",
            table_schemas={"input": ["text", "id"]},
            data_path="/data/reviews.csv",
        )

        assert path.exists()

        bundle = load_plan(path)
        assert bundle["instruction"] == "keep battery reviews"
        assert bundle["table_schemas"] == {"input": ["text", "id"]}
        assert bundle["data_path"] == "/data/reviews.csv"

        loaded_plan = bundle["plan"]
        assert len(loaded_plan.nodes) == 3
        assert loaded_plan.nodes[1].name == "OpTextRelevance"
        assert loaded_plan.nodes[1].resolved_params()["query"] == "battery"


def test_dump_without_optional_fields():
    plan = _make_plan()
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "minimal.json"
        dump_plan(path, plan)

        bundle = load_plan(path)
        assert bundle["instruction"] == ""
        assert bundle["data_path"] is None
        assert len(bundle["plan"].nodes) == 3


def test_dump_handles_non_ascii_instruction():
    # Planners sometimes emit curly quotes, arrows, ellipses — ensure_ascii=False
    # only works if the file is opened with utf-8 encoding.
    plan = _make_plan()
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "unicode.json"
        dump_plan(
            path, plan,
            instruction="match “curly-quoted” brand — same color → True …",
            table_schemas={"input": ["text"]},
        )
        bundle = load_plan(path)
        assert "curly-quoted" in bundle["instruction"]
        assert "→" in bundle["instruction"]


def test_dump_valid_json():
    plan = _make_plan()
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "check.json"
        dump_plan(path, plan, instruction="test")

        with open(path) as f:
            data = json.load(f)
        assert "plan" in data
        assert "instruction" in data
        catalog_node = data["plan"]["nodes"][1]
        assert "params" in catalog_node
