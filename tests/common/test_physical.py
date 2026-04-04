"""
Tests for common/physical.py (M9-0).

Covers build_catalog_params():
- literal params only
- tune only (logical: uses default; physical: uses value)
- literal params + tune combined
- key conflict raises ValueError
- meta keys always present
"""
from __future__ import annotations

import pytest

from cadenza.common.logical import CatalogNode, TuneSpec
from cadenza.common.physical import build_catalog_params


def _node(**kwargs) -> CatalogNode:
    defaults = dict(id="c0", name="OpTextCls", input="n0", output_prefix="cls_")
    defaults.update(kwargs)
    return CatalogNode(**defaults)


class TestBuildCatalogParams:
    def test_empty_node_has_meta_keys(self):
        params = build_catalog_params(_node())
        assert params["__node_id__"] == "c0"
        assert params["__op_name__"] == "OpTextCls"

    def test_literal_params_are_included(self):
        n = _node(params={"labels": ["pos", "neg"], "threshold": 0.3})
        params = build_catalog_params(n, literal_params={"labels": ["pos", "neg"], "threshold": 0.3})
        assert params["labels"] == ["pos", "neg"]
        assert params["threshold"] == 0.3

    def test_tune_logical_uses_default(self):
        n = _node(tune={"router_p0": TuneSpec(default=0.0, range=(-5.0, 5.0))})
        params = build_catalog_params(n)
        assert params["router_p0"] == 0.0  # value=None → uses default

    def test_tune_physical_uses_value(self):
        n = _node(tune={"router_p0": TuneSpec(default=0.0, range=(-5.0, 5.0), value=1.5)})
        params = build_catalog_params(n)
        assert params["router_p0"] == 1.5

    def test_tune_value_zero_not_default(self):
        n = _node(tune={"alpha": TuneSpec(default=0.9, range=(0.0, 1.0), value=0.0)})
        params = build_catalog_params(n)
        assert params["alpha"] == 0.0

    def test_combined_literal_params_and_tune(self):
        n = _node(
            params={"labels": ["a", "b"]},
            tune={"router_p0": TuneSpec(default=0.0, range=(-5.0, 5.0), value=0.3)},
        )
        params = build_catalog_params(n, literal_params={"labels": ["a", "b"]})
        assert params["labels"] == ["a", "b"]
        assert params["router_p0"] == 0.3
        assert params["__node_id__"] == "c0"
        assert params["__op_name__"] == "OpTextCls"

    def test_key_conflict_raises_value_error(self):
        n = _node(
            params={"router_p0": 999},
            tune={"router_p0": TuneSpec(default=0.0, range=(-5.0, 5.0))},
        )
        with pytest.raises(ValueError, match="router_p0"):
            build_catalog_params(n, literal_params={"router_p0": 999})

    def test_multiple_tune_params(self):
        n = _node(
            tune={
                "alpha": TuneSpec(default=0.5, range=(0.0, 1.0), value=0.7),
                "beta": TuneSpec(default=1.0, range=(0.0, 2.0)),
            }
        )
        params = build_catalog_params(n)
        assert params["alpha"] == 0.7
        assert params["beta"] == 1.0  # default

    def test_meta_keys_not_overridden_by_params(self):
        n = _node(params={"some_key": "val"})
        params = build_catalog_params(n, literal_params={"some_key": "val"})
        assert params["__node_id__"] == "c0"
        assert params["__op_name__"] == "OpTextCls"

    def test_different_node_ids(self):
        n1 = _node(id="x1", name="OpA")
        n2 = _node(id="x2", name="OpB")
        p1 = build_catalog_params(n1)
        p2 = build_catalog_params(n2)
        assert p1["__node_id__"] == "x1"
        assert p1["__op_name__"] == "OpA"
        assert p2["__node_id__"] == "x2"
        assert p2["__op_name__"] == "OpB"
