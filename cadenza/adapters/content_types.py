"""Multimodal content block type definitions.

Each content piece is explicitly typed so that text, image,
and audio can be mixed within a single message.

Usage example::

    from cadenza.adapters.content_types import TextContent, ImageContent, AudioContent

    parts = [
        TextContent(text="Describe this image:"),
        ImageContent(url="data:image/png;base64,iVBORw0KGgo..."),
    ]
    msg = Message(role="user", content=parts)
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Literal, Union


@dataclass
class TextContent:
    """Plain text content block."""

    text: str
    type: Literal["text"] = field(default="text", init=False)


@dataclass
class ImageContent:
    """Image content block.

    url:
        HTTP(S) URL or base64 data URI.
        e.g. "https://example.com/img.png"
        e.g. "data:image/png;base64,iVBORw0KGgo..."

    detail:
        The detail parameter for the OpenAI vision API. "auto" | "low" | "high".
    """

    url: str
    detail: Literal["auto", "low", "high"] = "auto"
    type: Literal["image"] = field(default="image", init=False)


@dataclass
class AudioContent:
    """Audio content block.

    data:
        Base64-encoded audio data (raw bytes encoded as a base64 string).

    format:
        Audio format. "wav" | "mp3" | "flac" | "ogg" etc.
    """

    data: str
    format: str
    type: Literal["audio"] = field(default="audio", init=False)


# Union of the three types — used as the element type of Message.content lists
ContentPart = Union[TextContent, ImageContent, AudioContent]


def serialize_part(part: ContentPart) -> dict:
    """Converts a ContentPart to a JSON-serializable dict (used for cache key generation, etc.)."""
    return dataclasses.asdict(part)


def serialize_content(content: str | list[ContentPart]) -> object:
    """Converts Message.content to a JSON-serializable form."""
    if isinstance(content, str):
        return content
    return [serialize_part(p) for p in content]
