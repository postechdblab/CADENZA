"""
planner/logical/sample_policy.py
─────────────────────────────────
Column-level sample rendering policies for Data-Aware Logical Planning.

Each policy decides how to render a single cell value into a compact
prompt-friendly string.  Policies are registered in a SamplePolicyRegistry
and checked in priority order (first match wins).

Exported:
    ColumnSamplePolicy      — abstract base
    TextSamplePolicy        — string columns (truncate + content-type tag)
    ImageSamplePolicy       — image columns (metadata only)
    NumericSamplePolicy     — int / float / bool
    FallbackSamplePolicy    — catch-all (type name)
    SamplePolicyRegistry    — ordered policy list with .render()
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, List


# ── Abstract base ────────────────────────────────────────────────────────────

class ColumnSamplePolicy(ABC):
    """Renders a single cell value into a prompt-friendly string."""

    @abstractmethod
    def matches(self, dtype: str, value: Any) -> bool:
        """Return True if this policy handles the given dtype/value."""
        ...

    @abstractmethod
    def render(self, value: Any) -> str:
        """Convert a cell value to a compact string representation."""
        ...


# ── Text ─────────────────────────────────────────────────────────────────────

_HTML_RE = re.compile(r"<\s*[a-zA-Z][^>]*>")
_JSON_RE = re.compile(r"^\s*[\[{]")


def _detect_text_tag(text: str) -> str:
    if _HTML_RE.search(text[:200]):
        return "[HTML]"
    if _JSON_RE.match(text):
        return "[JSON]"
    return "[PLAIN]"


class TextSamplePolicy(ColumnSamplePolicy):
    """Short text verbatim; long text truncated with content-type tag."""

    def __init__(self, max_chars: int = 120):
        self.max_chars = max_chars

    def matches(self, dtype: str, value: Any) -> bool:
        return dtype == "string" and isinstance(value, str)

    def render(self, value: Any) -> str:
        if len(value) <= self.max_chars:
            return f'"{value}"'
        tag = _detect_text_tag(value)
        truncated = value[: self.max_chars]
        return f'"{truncated}..." {tag}, {len(value)} chars'


# ── Image ────────────────────────────────────────────────────────────────────

class ImageSamplePolicy(ColumnSamplePolicy):
    """Renders image metadata only — never the actual pixel data."""

    def matches(self, dtype: str, value: Any) -> bool:
        return dtype == "image"

    def render(self, value: Any) -> str:
        if value is None:
            return "[IMAGE null]"

        # PIL Image
        if hasattr(value, "size") and hasattr(value, "mode"):
            w, h = value.size
            fmt = getattr(value, "format", None) or "?"
            return f"[IMAGE {w}x{h} {value.mode} {fmt}]"

        # Raw bytes
        if isinstance(value, (bytes, bytearray)):
            return f"[IMAGE {len(value)} bytes]"

        # Path string
        if isinstance(value, str):
            # Show just the filename
            name = value.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
            return f"[IMAGE {name}]"

        return f"[IMAGE {type(value).__name__}]"


# ── Numeric ──────────────────────────────────────────────────────────────────

class NumericSamplePolicy(ColumnSamplePolicy):
    """int / float / bool rendered as-is."""

    def matches(self, dtype: str, value: Any) -> bool:
        return dtype in ("int", "float", "bool")

    def render(self, value: Any) -> str:
        return str(value)


# ── Fallback ─────────────────────────────────────────────────────────────────

class FallbackSamplePolicy(ColumnSamplePolicy):
    """Catch-all: renders the Python type name."""

    def matches(self, dtype: str, value: Any) -> bool:
        return True

    def render(self, value: Any) -> str:
        if value is None:
            return "None"
        return f"[{type(value).__name__}]"


# ── Registry ─────────────────────────────────────────────────────────────────

@dataclass
class SamplePolicyRegistry:
    """Ordered list of policies. First matching policy wins."""

    policies: List[ColumnSamplePolicy] = field(default_factory=list)

    def render(self, dtype: str, value: Any) -> str:
        for p in self.policies:
            if p.matches(dtype, value):
                return p.render(value)
        return FallbackSamplePolicy().render(value)

    @staticmethod
    def default() -> "SamplePolicyRegistry":
        return SamplePolicyRegistry(policies=[
            ImageSamplePolicy(),
            NumericSamplePolicy(),
            TextSamplePolicy(max_chars=120),
            FallbackSamplePolicy(),
        ])
