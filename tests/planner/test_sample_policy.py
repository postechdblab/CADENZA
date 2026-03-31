"""
T-SP-* — SamplePolicy tests.

Tests for column-level sample rendering policies used by the Logical Planner
to include data samples in prompts without token explosion.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from cadenza.planner.logical.sample_policy import (
    ColumnSamplePolicy,
    FallbackSamplePolicy,
    ImageSamplePolicy,
    NumericSamplePolicy,
    SamplePolicyRegistry,
    TextSamplePolicy,
)


# ── T-SP-01: TextSamplePolicy ───────────────────────────────────────────────

class TestTextSamplePolicy:

    def test_short_text_rendered_verbatim(self):
        p = TextSamplePolicy(max_chars=120)
        assert p.render("Hello world") == '"Hello world"'

    def test_long_text_truncated_with_char_count(self):
        p = TextSamplePolicy(max_chars=30)
        text = "a" * 100
        result = p.render(text)
        assert result.startswith('"')
        assert "..." in result
        assert "100 chars" in result

    def test_html_text_tagged(self):
        p = TextSamplePolicy(max_chars=20)
        text = "<p>The reebok Verona Supreme 2 is a running shoe with a difference</p>"
        result = p.render(text)
        assert "[HTML]" in result

    def test_json_text_tagged(self):
        p = TextSamplePolicy(max_chars=10)
        text = '{"key": "value", "nested": {"a": 1}}'
        result = p.render(text)
        assert "[JSON]" in result

    def test_plain_text_tagged(self):
        p = TextSamplePolicy(max_chars=10)
        text = "This is a normal sentence that is quite long for the limit."
        result = p.render(text)
        assert "[PLAIN]" in result

    def test_matches_string_dtype(self):
        p = TextSamplePolicy()
        assert p.matches("string", "hello")
        assert not p.matches("int", "hello")
        assert not p.matches("image", "hello")

    def test_none_value_handled(self):
        p = TextSamplePolicy()
        assert not p.matches("string", None)

    def test_custom_max_chars(self):
        p = TextSamplePolicy(max_chars=5)
        result = p.render("abcdefghij")
        assert '"abcde...' in result


# ── T-SP-02: ImageSamplePolicy ──────────────────────────────────────────────

class TestImageSamplePolicy:

    def test_matches_image_dtype(self):
        p = ImageSamplePolicy()
        assert p.matches("image", "anything")
        assert not p.matches("string", "hello")

    def test_pil_image_renders_metadata(self):
        """PIL Image → shows dimensions and mode."""
        p = ImageSamplePolicy()
        img = MagicMock()
        img.size = (640, 480)
        img.mode = "RGB"
        img.format = "JPEG"
        result = p.render(img)
        assert "[IMAGE" in result
        assert "640" in result
        assert "480" in result

    def test_bytes_renders_size(self):
        """Raw bytes → shows byte size."""
        p = ImageSamplePolicy()
        data = b"\x89PNG" + b"\x00" * 1000
        result = p.render(data)
        assert "[IMAGE" in result
        # Should show byte size
        assert "1004" in result or "1.0" in result

    def test_path_string_renders_path(self):
        """String path (when dtype=image) → shows path."""
        p = ImageSamplePolicy()
        result = p.render("/data/images/photo.jpg")
        assert "[IMAGE" in result
        assert "photo.jpg" in result

    def test_none_renders_null(self):
        p = ImageSamplePolicy()
        result = p.render(None)
        assert "[IMAGE" in result
        assert "null" in result.lower() or "none" in result.lower()


# ── T-SP-03: NumericSamplePolicy ────────────────────────────────────────────

class TestNumericSamplePolicy:

    def test_matches_numeric_dtypes(self):
        p = NumericSamplePolicy()
        assert p.matches("int", 42)
        assert p.matches("float", 3.14)
        assert p.matches("bool", True)
        assert not p.matches("string", "hello")
        assert not p.matches("image", None)

    def test_int_rendered(self):
        p = NumericSamplePolicy()
        assert p.render(42) == "42"

    def test_float_rendered(self):
        p = NumericSamplePolicy()
        assert p.render(3.14) == "3.14"

    def test_bool_rendered(self):
        p = NumericSamplePolicy()
        assert p.render(True) == "True"

    def test_none_rendered(self):
        p = NumericSamplePolicy()
        assert p.render(None) == "None"


# ── T-SP-04: FallbackSamplePolicy ───────────────────────────────────────────

class TestFallbackSamplePolicy:

    def test_always_matches(self):
        p = FallbackSamplePolicy()
        assert p.matches("anything", object())
        assert p.matches("vector", [1.0, 2.0])

    def test_renders_type_name(self):
        p = FallbackSamplePolicy()
        assert p.render([1, 2, 3]) == "[list]"
        assert p.render({"a": 1}) == "[dict]"

    def test_renders_none(self):
        p = FallbackSamplePolicy()
        assert "None" in p.render(None)


# ── T-SP-05: SamplePolicyRegistry ───────────────────────────────────────────

class TestSamplePolicyRegistry:

    def test_default_registry_has_all_policies(self):
        reg = SamplePolicyRegistry.default()
        assert len(reg.policies) >= 4

    def test_first_matching_policy_wins(self):
        """Policies are checked in order; first match is used."""
        reg = SamplePolicyRegistry.default()
        # string dtype → TextSamplePolicy (not Fallback)
        result = reg.render("string", "hello")
        assert '"hello"' == result

    def test_image_dtype_uses_image_policy(self):
        reg = SamplePolicyRegistry.default()
        result = reg.render("image", b"\x89PNG\x00" * 10)
        assert "[IMAGE" in result

    def test_unknown_dtype_uses_fallback(self):
        reg = SamplePolicyRegistry.default()
        result = reg.render("vector", [1.0, 2.0, 3.0])
        assert "[list]" in result

    def test_custom_registry(self):
        """Custom policy can override default behavior."""

        class AlwaysRedacted(ColumnSamplePolicy):
            def matches(self, dtype, value):
                return True
            def render(self, value):
                return "[REDACTED]"

        reg = SamplePolicyRegistry(policies=[AlwaysRedacted()])
        assert reg.render("string", "secret") == "[REDACTED]"
        assert reg.render("int", 42) == "[REDACTED]"

    def test_numeric_before_fallback(self):
        reg = SamplePolicyRegistry.default()
        assert reg.render("int", 42) == "42"
        assert reg.render("float", 3.14) == "3.14"
        assert reg.render("bool", False) == "False"
