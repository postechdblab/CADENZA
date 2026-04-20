"""
Tests for execution/plan_validator.py — PlanValidator stages 2, 3, 4
and engine integration.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pandas as pd
import pytest

from cadenza.catalog.catalog import (
    CadenzaCatalog,
    ColumnSpec,
    LogicalOpSpec,
    PhysicalImplSpec,
)
from cadenza.common.logical import (
    AntiJoinNode,
    CatalogNode,
    DistinctNode,
    ExprCall,
    FilterNode,
    FlatMapEmitFn,
    FlatMapEmitFrom,
    FlatMapNode,
    JoinNode,
    JoinOn,
    LimitNode,
    MapNode,
    Measure,
    Plan,
    ProjectNode,
    ReduceNode,
    ScanNode,
    SemiJoinNode,
    SortBy,
    SortNode,
    TopKNode,
)
from cadenza.execution.engine import CadenzaEngine
from cadenza.execution.plan_validator import PlanValidator, ValidationError
from tests.execution.conftest import _MockMapOp


# ── Helpers ───────────────────────────────────────────────────────────────────

def _plan(*nodes, output: str) -> Plan:
    return Plan(nodes=list(nodes), output=output)


_SCHEMAS = {
    "docs": ["id", "text", "score"],
    "meta": ["id", "tag"],
}

_EMPTY_CAT = CadenzaCatalog()


def _validator(catalog=None) -> PlanValidator:
    return PlanValidator(catalog or _EMPTY_CAT)


def _logical_op(name: str, bindings: dict) -> LogicalOpSpec:
    return LogicalOpSpec(
        name=name,
        op_type="MAP",
        modality="text",
        category="ATTRIBUTIVE",
        description="test op",
        bindings=bindings,
        outputs=[ColumnSpec(name="out", dtype="string")],
    )


def _catalog_with_logical(name: str, bindings: dict) -> CadenzaCatalog:
    cat = CadenzaCatalog()
    cat.register_logical(_logical_op(name, bindings))
    return cat


def _catalog_with_both(name: str, bindings: dict, op=None) -> CadenzaCatalog:
    cat = _catalog_with_logical(name, bindings)
    impl = PhysicalImplSpec(
        impl_id=f"{name}_impl",
        logical_name=name,
        backend="cascade",
        operator=op or _MockMapOp(),
    )
    cat.register_physical(impl)
    return cat


# ── Stage 2: Column reference validation ─────────────────────────────────────

class TestStage2Columns:

    def test_project_keep_missing_col(self):
        plan = _plan(
            ScanNode(id="s", table="docs"),
            ProjectNode(id="p", input="s", keep=["id", "missing"]),
            output="p",
        )
        errs = _validator().validate(plan, _SCHEMAS)
        assert len(errs) == 1
        assert errs[0].error_code == "MISSING_COLUMN"
        assert errs[0].node_id == "p"
        assert "missing" in errs[0].detail

    def test_project_keep_all_present(self):
        plan = _plan(
            ScanNode(id="s", table="docs"),
            ProjectNode(id="p", input="s", keep=["id", "text"]),
            output="p",
        )
        assert _validator().validate(plan, _SCHEMAS) == []

    def test_join_left_col_missing(self):
        plan = _plan(
            ScanNode(id="l", table="docs"),
            ScanNode(id="r", table="meta"),
            JoinNode(id="j", left="l", right="r",
                     on=[JoinOn(left="ghost", right="id")]),
            output="j",
        )
        errs = _validator().validate(plan, _SCHEMAS)
        assert any(e.error_code == "MISSING_COLUMN" and "ghost" in e.detail
                   for e in errs)

    def test_join_right_col_missing(self):
        plan = _plan(
            ScanNode(id="l", table="docs"),
            ScanNode(id="r", table="meta"),
            JoinNode(id="j", left="l", right="r",
                     on=[JoinOn(left="id", right="ghost")]),
            output="j",
        )
        errs = _validator().validate(plan, _SCHEMAS)
        assert any("ghost" in e.detail for e in errs)

    def test_semi_join_valid_cols(self):
        plan = _plan(
            ScanNode(id="l", table="docs"),
            ScanNode(id="r", table="meta"),
            SemiJoinNode(id="sj", left="l", right="r",
                         on=[JoinOn(left="id", right="id")]),
            output="sj",
        )
        assert _validator().validate(plan, _SCHEMAS) == []

    def test_anti_join_left_col_missing(self):
        plan = _plan(
            ScanNode(id="l", table="docs"),
            ScanNode(id="r", table="meta"),
            AntiJoinNode(id="aj", left="l", right="r",
                         on=[JoinOn(left="noexist", right="id")]),
            output="aj",
        )
        errs = _validator().validate(plan, _SCHEMAS)
        assert any("noexist" in e.detail for e in errs)

    def test_sort_by_key_missing(self):
        plan = _plan(
            ScanNode(id="s", table="docs"),
            SortNode(id="srt", input="s",
                     by=[SortBy(key="ghost", order="DESC")]),
            output="srt",
        )
        errs = _validator().validate(plan, _SCHEMAS)
        assert len(errs) == 1
        assert "ghost" in errs[0].detail

    def test_topk_by_key_present(self):
        plan = _plan(
            ScanNode(id="s", table="docs"),
            TopKNode(id="t", input="s",
                     by=[SortBy(key="score", order="DESC")], k=3),
            output="t",
        )
        assert _validator().validate(plan, _SCHEMAS) == []

    def test_distinct_subset_missing(self):
        plan = _plan(
            ScanNode(id="s", table="docs"),
            DistinctNode(id="d", input="s", subset=["ghost"]),
            output="d",
        )
        errs = _validator().validate(plan, _SCHEMAS)
        assert len(errs) == 1
        assert "ghost" in errs[0].detail

    def test_reduce_group_by_missing(self):
        plan = _plan(
            ScanNode(id="s", table="docs"),
            ReduceNode(id="r", input="s", group_by=["ghost"],
                       measures=[Measure(agg="COUNT", input="id", output="cnt")]),
            output="r",
        )
        errs = _validator().validate(plan, _SCHEMAS)
        assert any("ghost" in e.detail for e in errs)

    def test_reduce_measure_input_missing(self):
        plan = _plan(
            ScanNode(id="s", table="docs"),
            ReduceNode(id="r", input="s", group_by=["id"],
                       measures=[Measure(agg="SUM", input="ghost", output="total")]),
            output="r",
        )
        errs = _validator().validate(plan, _SCHEMAS)
        assert any("ghost" in e.detail for e in errs)

    def test_reduce_pick_best_score_missing(self):
        plan = _plan(
            ScanNode(id="s", table="docs"),
            ReduceNode(id="r", input="s", group_by=["id"],
                       measures=[Measure(agg="PICK_BEST", score="ghost",
                                         take=["text"], output_prefix="b_")]),
            output="r",
        )
        errs = _validator().validate(plan, _SCHEMAS)
        assert any("ghost" in e.detail for e in errs)

    def test_catalog_params_source_missing(self):
        cat = _catalog_with_logical("Op", {"input": "string"})
        plan = _plan(
            ScanNode(id="s", table="docs"),
            CatalogNode(id="c", name="Op", input="s",
                        params={"input": {"col": "ghost"}}, output_prefix="op_"),
            output="c",
        )
        errs = PlanValidator(cat).validate(plan, _SCHEMAS)
        assert any("ghost" in e.detail for e in errs)

    def test_catalog_missing_output_prefix(self):
        cat = _catalog_with_logical("Op", {"input": "string"})
        plan = _plan(
            ScanNode(id="s", table="docs"),
            CatalogNode(id="c", name="Op", input="s",
                        params={"input": {"col": "text"}}),
            output="c",
        )
        errs = PlanValidator(cat).validate(plan, _SCHEMAS)
        assert len(errs) >= 1
        assert any(e.error_code == "MISSING_PREFIX" for e in errs)

    def test_error_includes_available_columns(self):
        plan = _plan(
            ScanNode(id="s", table="docs"),
            ProjectNode(id="p", input="s", keep=["ghost"]),
            output="p",
        )
        errs = _validator().validate(plan, _SCHEMAS)
        assert len(errs[0].available_columns) > 0
        assert "id" in errs[0].available_columns

    def test_column_available_after_map_is_valid_downstream(self):
        # MAP adds "low_text"; PROJECT uses it — should be valid
        plan = _plan(
            ScanNode(id="s", table="docs"),
            MapNode(id="m", input="s",
                    adds={"low_text": ExprCall(fn="lower", args=["text"])}),
            ProjectNode(id="p", input="m", keep=["id", "low_text"]),
            output="p",
        )
        assert _validator().validate(plan, _SCHEMAS) == []


# ── Stage 2b: Slot modality validation ───────────────────────────────────────

class TestStage2bModality:

    def test_text_op_on_image_column_rejected(self):
        import pandas as pd
        cat = _catalog_with_logical("OpTxt", {"input": "string"})
        plan = _plan(
            ScanNode(id="s", table="docs"),
            CatalogNode(id="c", name="OpTxt", input="s",
                        params={"input": {"col": "images"}},
                        output_prefix="op_"),
            output="c",
        )
        # Sample shows `images` is a PIL-like image object.
        class _FakePil:
            size = (1, 1); mode = "RGB"
            def tobytes(self): return b""
        samples = {"docs": pd.DataFrame({"id": [1], "text": ["x"], "score": [0.0], "images": [_FakePil()]})}
        schemas = {"docs": ["id", "text", "score", "images"]}
        errs = PlanValidator(cat).validate(plan, schemas, data_samples=samples)
        assert any(e.error_code == "MODALITY_MISMATCH" for e in errs)

    def test_image_op_on_image_column_passes(self):
        import pandas as pd
        cat = _catalog_with_logical("OpImg", {"image": "image"})
        plan = _plan(
            ScanNode(id="s", table="docs"),
            CatalogNode(id="c", name="OpImg", input="s",
                        params={"image": {"col": "images"}},
                        output_prefix="op_"),
            output="c",
        )
        class _FakePil:
            size = (1, 1); mode = "RGB"
            def tobytes(self): return b""
        samples = {"docs": pd.DataFrame({"id": [1], "text": ["x"], "score": [0.0], "images": [_FakePil()]})}
        schemas = {"docs": ["id", "text", "score", "images"]}
        errs = PlanValidator(cat).validate(plan, schemas, data_samples=samples)
        assert not any(e.error_code == "MODALITY_MISMATCH" for e in errs)

    def test_no_data_samples_skips_check(self):
        cat = _catalog_with_logical("OpTxt", {"input": "string"})
        plan = _plan(
            ScanNode(id="s", table="docs"),
            CatalogNode(id="c", name="OpTxt", input="s",
                        params={"input": {"col": "text"}},
                        output_prefix="op_"),
            output="c",
        )
        # No data_samples → modality stage silently skipped.
        errs = PlanValidator(cat).validate(plan, _SCHEMAS)
        assert not any(e.error_code == "MODALITY_MISMATCH" for e in errs)

    def test_multi_table_same_col_different_modality_abstains(self):
        # Two tables each define `photo` — one holds strings, the other PILs.
        # The planner's actual reference could resolve either way without
        # provenance, so Stage 2b must abstain rather than emit a false
        # MODALITY_MISMATCH against one of them.
        import pandas as pd

        class _FakePil:
            size = (1, 1); mode = "RGB"
            def tobytes(self): return b""

        cat = _catalog_with_logical("OpTxt", {"input": "string"})
        plan = _plan(
            ScanNode(id="s", table="docs"),
            CatalogNode(id="c", name="OpTxt", input="s",
                        params={"input": {"col": "photo"}},
                        output_prefix="op_"),
            output="c",
        )
        samples = {
            "docs": pd.DataFrame({"id": [1], "text": ["x"], "score": [0.0],
                                  "photo": ["caption of the photo"]}),
            "other": pd.DataFrame({"photo": [_FakePil()]}),
        }
        schemas = {"docs": ["id", "text", "score", "photo"], "other": ["photo"]}
        errs = PlanValidator(cat).validate(plan, schemas, data_samples=samples)
        assert not any(e.error_code == "MODALITY_MISMATCH" for e in errs)

    def test_mixed_column_with_leading_none_does_not_false_flag(self):
        import pandas as pd
        cat = _catalog_with_logical("OpTxt", {"input": "string"})
        plan = _plan(
            ScanNode(id="s", table="docs"),
            CatalogNode(id="c", name="OpTxt", input="s",
                        params={"input": {"col": "blurb"}},
                        output_prefix="op_"),
            output="c",
        )
        # blurb starts with None, then plain text — modality should resolve
        # to "string" and Stage 2b must pass.
        samples = {"docs": pd.DataFrame({
            "id": [1, 2, 3], "text": ["x", "y", "z"], "score": [0.0, 0.0, 0.0],
            "blurb": [None, "a caption", "another caption"],
        })}
        schemas = {"docs": ["id", "text", "score", "blurb"]}
        errs = PlanValidator(cat).validate(plan, schemas, data_samples=samples)
        assert not any(e.error_code == "MODALITY_MISMATCH" for e in errs)

    def test_derived_column_absent_from_samples_silently_skipped(self):
        import pandas as pd
        # MAP introduces an `excerpt` column not present in data_samples.
        # Downstream CATALOG that binds that column should not explode
        # just because Stage 2b can't see it.
        cat = _catalog_with_logical("OpTxt", {"input": "string"})
        plan = _plan(
            ScanNode(id="s", table="docs"),
            MapNode(id="m", input="s",
                    adds={"excerpt": ExprCall(fn="lower", args=["text"])}),
            CatalogNode(id="c", name="OpTxt", input="m",
                        params={"input": {"col": "excerpt"}},
                        output_prefix="op_"),
            output="c",
        )
        samples = {"docs": pd.DataFrame({"id": [1], "text": ["x"], "score": [0.0]})}
        errs = PlanValidator(cat).validate(plan, _SCHEMAS, data_samples=samples)
        # No MODALITY_MISMATCH — derived column is invisible to this stage.
        assert not any(e.error_code == "MODALITY_MISMATCH" for e in errs)

    def test_audio_op_on_text_column_rejected(self):
        import pandas as pd
        cat = _catalog_with_logical("OpAud", {"input": "audio"})
        plan = _plan(
            ScanNode(id="s", table="docs"),
            CatalogNode(id="c", name="OpAud", input="s",
                        params={"input": {"col": "text"}},
                        output_prefix="op_"),
            output="c",
        )
        samples = {"docs": pd.DataFrame({
            "id": [1], "text": ["hello world"], "score": [0.0],
        })}
        errs = PlanValidator(cat).validate(plan, _SCHEMAS, data_samples=samples)
        assert any(e.error_code == "MODALITY_MISMATCH" for e in errs)


# ── Stage 3: Catalog validation ───────────────────────────────────────────────

class TestStage3Catalog:

    def test_unknown_operator(self):
        plan = _plan(
            ScanNode(id="s", table="docs"),
            CatalogNode(id="c", name="NoSuchOp", input="s", output_prefix="op_"),
            output="c",
        )
        errs = PlanValidator(_EMPTY_CAT).validate(plan, _SCHEMAS)
        assert len(errs) == 1
        assert errs[0].error_code == "UNKNOWN_OPERATOR"
        assert errs[0].node_id == "c"

    def test_registered_operator_passes(self):
        cat = _catalog_with_logical("MyOp", {"input": "string"})
        plan = _plan(
            ScanNode(id="s", table="docs"),
            CatalogNode(id="c", name="MyOp", input="s",
                        params={"input": {"col": "text"}}, output_prefix="op_"),
            output="c",
        )
        errs = PlanValidator(cat).validate(plan, _SCHEMAS)
        # stage 3 should be clean (stage 2 col "text" exists)
        assert all(e.stage != 3 for e in errs)

    def test_no_catalog_nodes_passes(self):
        plan = _plan(
            ScanNode(id="s", table="docs"),
            LimitNode(id="l", input="s", n=5),
            output="l",
        )
        assert _validator().validate(plan, _SCHEMAS) == []

    def test_multiple_catalog_nodes_both_checked(self):
        plan = _plan(
            ScanNode(id="s", table="docs"),
            CatalogNode(id="c1", name="Op1", input="s", output_prefix="a_"),
            CatalogNode(id="c2", name="Op2", input="c1", output_prefix="b_"),
            output="c2",
        )
        errs = PlanValidator(_EMPTY_CAT).validate(plan, _SCHEMAS)
        node_ids = {e.node_id for e in errs if e.error_code == "UNKNOWN_OPERATOR"}
        assert "c1" in node_ids
        assert "c2" in node_ids


# ── Stage 4: Capability validation ────────────────────────────────────────────

class TestStage4Capability:

    def test_filter_compound_predicate(self):
        plan = _plan(
            ScanNode(id="s", table="docs"),
            FilterNode(id="f", input="s",
                       where={"fn": "xor", "args": [
                           {"fn": "contains", "args": [{"col": "text"}, "spam"]},
                           {"fn": "gt", "args": [{"col": "score"}, 0.5]},
                       ]}),
            output="f",
        )
        errs = _validator().validate(plan, _SCHEMAS)
        assert len(errs) == 1
        assert errs[0].error_code == "UNSUPPORTED_PREDICATE"
        assert errs[0].node_id == "f"

    def test_filter_valid_arithmetic(self):
        plan = _plan(
            ScanNode(id="s", table="docs"),
            FilterNode(id="f", input="s", where={"fn": "gt", "args": [{"col": "score"}, 0.5]}),
            output="f",
        )
        assert _validator().validate(plan, _SCHEMAS) == []

    def test_filter_unknown_fn(self):
        plan = _plan(
            ScanNode(id="s", table="docs"),
            FilterNode(id="f", input="s", where={"fn": "unknown_fn", "args": [{"col": "text"}, "x"]}),
            output="f",
        )
        errs = _validator().validate(plan, _SCHEMAS)
        assert any(e.error_code == "UNSUPPORTED_PREDICATE" for e in errs)

    def test_map_unknown_fn(self):
        plan = _plan(
            ScanNode(id="s", table="docs"),
            MapNode(id="m", input="s",
                    adds={"x": ExprCall(fn="bad_fn", args=["text"])}),
            output="m",
        )
        errs = _validator().validate(plan, _SCHEMAS)
        assert len(errs) == 1
        assert errs[0].error_code == "UNSUPPORTED_FN"

    def test_map_valid_fn(self):
        plan = _plan(
            ScanNode(id="s", table="docs"),
            MapNode(id="m", input="s",
                    adds={"low": ExprCall(fn="lower", args=["text"])}),
            output="m",
        )
        assert _validator().validate(plan, _SCHEMAS) == []

    def test_map_nested_unknown_fn(self):
        # lower(bad_fn(text)) — nested bad fn should also be caught
        plan = _plan(
            ScanNode(id="s", table="docs"),
            MapNode(id="m", input="s",
                    adds={"x": ExprCall(fn="lower",
                                        args=[ExprCall(fn="bad_fn", args=["text"])])}),
            output="m",
        )
        errs = _validator().validate(plan, _SCHEMAS)
        assert any(e.error_code == "UNSUPPORTED_FN" for e in errs)

    def test_flat_map_unknown_emit_fn(self):
        emit = FlatMapEmitFn(**{"fn": "bad_fn", "args": ["text"], "as": "tok"})
        plan = _plan(
            ScanNode(id="s", table="docs"),
            FlatMapNode(id="fm", input="s", emit=emit),
            output="fm",
        )
        errs = _validator().validate(plan, _SCHEMAS)
        assert len(errs) == 1
        assert errs[0].error_code == "UNSUPPORTED_FN"

    def test_flat_map_from_spec_skipped(self):
        # FlatMapEmitFrom has no fn — stage 4 should not flag it
        emit = FlatMapEmitFrom(**{"from": "text", "as": "tok"})
        plan = _plan(
            ScanNode(id="s", table="docs"),
            FlatMapNode(id="fm", input="s", emit=emit),
            output="fm",
        )
        assert _validator().validate(plan, _SCHEMAS) == []

    def test_reduce_unsupported_agg(self):
        # Pydantic enforces Literal agg types at construction time, so invalid
        # agg strings are rejected before PlanValidator even runs.
        import pydantic
        with pytest.raises(pydantic.ValidationError):
            Measure(agg="MEDIAN", input="score", output="med")

    def test_reduce_valid_agg(self):
        plan = _plan(
            ScanNode(id="s", table="docs"),
            ReduceNode(id="r", input="s", group_by=["id"],
                       measures=[Measure(agg="COUNT", input="text", output="cnt")]),
            output="r",
        )
        assert _validator().validate(plan, _SCHEMAS) == []

    def test_stage4_error_has_fix_hint(self):
        plan = _plan(
            ScanNode(id="s", table="docs"),
            FilterNode(id="f", input="s",
                       where={"fn": "xor", "args": [
                           {"fn": "contains", "args": [{"col": "text"}, "x"]},
                           {"fn": "gt", "args": [{"col": "score"}, 0.5]},
                       ]}),
            output="f",
        )
        errs = _validator().validate(plan, _SCHEMAS)
        assert errs[0].fix_hint != ""


# ── Engine integration ────────────────────────────────────────────────────────

class TestEngineIntegration:

    def test_engine_raises_on_missing_column(self):
        engine = CadenzaEngine(catalog=_EMPTY_CAT, rm=None)
        plan = _plan(
            ScanNode(id="s", table="docs"),
            ProjectNode(id="p", input="s", keep=["ghost"]),
            output="p",
        )
        from cadenza.execution.result import ExecutionError
        with pytest.raises(ExecutionError) as exc:
            engine.execute(plan, {"docs": pd.DataFrame({"id": [1], "text": ["a"]})})
        assert "ghost" in str(exc.value)

    def test_engine_raises_on_unsupported_predicate(self):
        engine = CadenzaEngine(catalog=_EMPTY_CAT, rm=None)
        plan = _plan(
            ScanNode(id="s", table="docs"),
            FilterNode(id="f", input="s",
                       where={"fn": "xor", "args": [
                           {"fn": "contains", "args": [{"col": "text"}, "x"]},
                           {"fn": "gt", "args": [{"col": "score"}, 0.5]},
                       ]}),
            output="f",
        )
        from cadenza.execution.result import ExecutionError
        with pytest.raises(ExecutionError):
            engine.execute(plan, {"docs": pd.DataFrame({"text": ["hi"], "score": [1.0]})})

    def test_engine_succeeds_on_valid_plan(self, tiny_tables):
        engine = CadenzaEngine(catalog=_EMPTY_CAT, rm=None)
        plan = _plan(
            ScanNode(id="s", table="docs"),
            FilterNode(id="f", input="s", where={"fn": "gt", "args": [{"col": "score"}, 0.5]}),
            ProjectNode(id="p", input="f", keep=["id", "score"]),
            output="p",
        )
        result = engine.execute(plan, tiny_tables)
        assert "id" in result.output.columns
        assert "score" in result.output.columns
