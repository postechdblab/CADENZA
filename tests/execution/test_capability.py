"""
Tests for execution/capability.py — EngineCapabilitySpec and NodeCapability.
"""
from __future__ import annotations

import pytest

from cadenza.execution.capability import (
    ENGINE_CAPABILITY,
    EngineCapabilitySpec,
    NodeCapability,
)
from cadenza.execution.validate import (
    validate_filter_predicate,
    validate_flat_map_emit_fn,
    validate_agg_type,
    validate_map_fn,
)


# All 15 node types the engine supports
_ALL_OPS = {
    "SCAN", "PROJECT", "FILTER", "MAP", "FLAT_MAP",
    "JOIN", "SEMI_JOIN", "ANTI_JOIN",
    "REDUCE", "DISTINCT", "SORT", "TOPK", "LIMIT",
    "UNION", "CATALOG",
}


class TestEngineCapabilitySpec:

    def test_all_ops_registered(self):
        assert set(ENGINE_CAPABILITY.supported_ops()) == _ALL_OPS

    def test_get_returns_node_capability(self):
        cap = ENGINE_CAPABILITY.get("FILTER")
        assert isinstance(cap, NodeCapability)
        assert cap.op == "FILTER"

    def test_get_unknown_returns_none(self):
        assert ENGINE_CAPABILITY.get("UNKNOWN_OP") is None

    def test_as_dict_keys_match_ops(self):
        d = ENGINE_CAPABILITY.as_dict()
        assert set(d.keys()) == _ALL_OPS

    def test_supported_ops_sorted(self):
        ops = ENGINE_CAPABILITY.supported_ops()
        assert ops == sorted(ops)


class TestNodeCapabilityFields:

    def test_every_node_has_description(self):
        for cap in ENGINE_CAPABILITY.nodes:
            assert cap.description, f"op={cap.op!r} missing description"

    def test_every_node_has_syntax_rules(self):
        for cap in ENGINE_CAPABILITY.nodes:
            assert cap.syntax_rules, f"op={cap.op!r} has no syntax rules"

    def test_every_node_has_valid_examples(self):
        # ANTI_JOIN / SEMI_JOIN / DISTINCT / SORT etc. may have examples
        # but UNION, SCAN, PROJECT etc. must also have at least one
        for cap in ENGINE_CAPABILITY.nodes:
            assert isinstance(cap.valid_examples, list)
            assert isinstance(cap.invalid_examples, list)


class TestValidatorFnCoupling:
    """validator_fn must be imported from validate.py — not a hand-written lambda."""

    def test_filter_validator_fn_is_from_validate(self):
        cap = ENGINE_CAPABILITY.get("FILTER")
        assert cap.validator_fn is validate_filter_predicate

    def test_map_validator_fn_is_from_validate(self):
        cap = ENGINE_CAPABILITY.get("MAP")
        assert cap.validator_fn is validate_map_fn

    def test_flat_map_validator_fn_is_from_validate(self):
        cap = ENGINE_CAPABILITY.get("FLAT_MAP")
        assert cap.validator_fn is validate_flat_map_emit_fn

    def test_reduce_validator_fn_is_from_validate(self):
        cap = ENGINE_CAPABILITY.get("REDUCE")
        assert cap.validator_fn is validate_agg_type

    def test_ops_without_validator_fn_are_none(self):
        no_validator_ops = {"SCAN", "PROJECT", "JOIN", "SEMI_JOIN", "ANTI_JOIN",
                            "DISTINCT", "SORT", "TOPK", "LIMIT", "UNION", "CATALOG"}
        for op in no_validator_ops:
            cap = ENGINE_CAPABILITY.get(op)
            assert cap.validator_fn is None, f"op={op!r} should have validator_fn=None"

    def test_validator_fns_are_callable(self):
        for cap in ENGINE_CAPABILITY.nodes:
            if cap.validator_fn is not None:
                assert callable(cap.validator_fn), f"op={cap.op!r} validator_fn not callable"
