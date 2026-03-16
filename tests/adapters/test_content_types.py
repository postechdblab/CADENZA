"""Tests for multimodal ContentPart types and Message multimodal support."""
from __future__ import annotations

import pytest

from cadenza.adapters.content_types import (
    AudioContent,
    ContentPart,
    ImageContent,
    TextContent,
    serialize_content,
    serialize_part,
)
from cadenza.adapters.azure import _format_content, _format_message, _format_part
from cadenza.adapters.types import Message


# ---------------------------------------------------------------------------
# ContentPart basic construction tests
# ---------------------------------------------------------------------------

class TestTextContent:
    def test_fields(self):
        t = TextContent(text="hello")
        assert t.text == "hello"

    def test_type_field_is_text(self):
        t = TextContent(text="hi")
        assert t.type == "text"

    def test_type_field_not_settable_via_init(self):
        # Since init=False, passing type in the constructor should be ignored
        # (dataclass init=False means it is not accepted as an __init__ parameter)
        t = TextContent(text="x")
        assert t.type == "text"

    def test_equality(self):
        assert TextContent(text="a") == TextContent(text="a")
        assert TextContent(text="a") != TextContent(text="b")


class TestImageContent:
    def test_fields_url(self):
        img = ImageContent(url="https://example.com/img.png")
        assert img.url == "https://example.com/img.png"
        assert img.detail == "auto"  # default value

    def test_fields_data_uri(self):
        img = ImageContent(url="data:image/png;base64,iVBORw0KGgo=", detail="high")
        assert img.url.startswith("data:image/png")
        assert img.detail == "high"

    def test_type_field_is_image(self):
        img = ImageContent(url="https://x.com/a.jpg")
        assert img.type == "image"

    def test_detail_low(self):
        img = ImageContent(url="https://x.com/a.jpg", detail="low")
        assert img.detail == "low"

    def test_equality(self):
        a = ImageContent(url="https://x.com/a.jpg", detail="auto")
        b = ImageContent(url="https://x.com/a.jpg", detail="auto")
        assert a == b

    def test_inequality_different_url(self):
        a = ImageContent(url="https://x.com/a.jpg")
        b = ImageContent(url="https://x.com/b.jpg")
        assert a != b


class TestAudioContent:
    def test_fields(self):
        audio = AudioContent(data="SGVsbG8=", format="wav")
        assert audio.data == "SGVsbG8="
        assert audio.format == "wav"

    def test_type_field_is_audio(self):
        audio = AudioContent(data="SGVsbG8=", format="mp3")
        assert audio.type == "audio"

    def test_various_formats(self):
        for fmt in ("wav", "mp3", "flac", "ogg"):
            a = AudioContent(data="abc=", format=fmt)
            assert a.format == fmt

    def test_equality(self):
        a = AudioContent(data="abc=", format="wav")
        b = AudioContent(data="abc=", format="wav")
        assert a == b


# ---------------------------------------------------------------------------
# serialize_part / serialize_content tests
# ---------------------------------------------------------------------------

class TestSerializePart:
    def test_text_content_serialized(self):
        result = serialize_part(TextContent(text="hello"))
        assert result == {"text": "hello", "type": "text"}

    def test_image_content_serialized(self):
        result = serialize_part(ImageContent(url="https://x.com/img.png", detail="low"))
        assert result == {"url": "https://x.com/img.png", "detail": "low", "type": "image"}

    def test_audio_content_serialized(self):
        result = serialize_part(AudioContent(data="SGVsbG8=", format="wav"))
        assert result == {"data": "SGVsbG8=", "format": "wav", "type": "audio"}


class TestSerializeContent:
    def test_string_passthrough(self):
        result = serialize_content("hello world")
        assert result == "hello world"

    def test_list_serialized(self):
        parts = [TextContent(text="hello"), ImageContent(url="https://x.com/img.png")]
        result = serialize_content(parts)
        assert isinstance(result, list)
        assert len(result) == 2
        assert result[0] == {"text": "hello", "type": "text"}
        assert result[1]["type"] == "image"

    def test_empty_list(self):
        result = serialize_content([])
        assert result == []

    def test_different_content_gives_different_serialization(self):
        r1 = serialize_content("hello")
        r2 = serialize_content([TextContent(text="hello")])
        # str and list must be distinguishable
        assert r1 != r2


# ---------------------------------------------------------------------------
# Message.as_parts() / is_multimodal() tests
# ---------------------------------------------------------------------------

class TestMessageAsPartsAndIsMultimodal:
    def test_str_content_as_parts_returns_text_content(self):
        m = Message(role="user", content="hello")
        parts = m.as_parts()
        assert len(parts) == 1
        assert isinstance(parts[0], TextContent)
        assert parts[0].text == "hello"

    def test_list_content_as_parts_returns_same_list(self):
        original = [TextContent(text="hi"), ImageContent(url="https://x.com/img.png")]
        m = Message(role="user", content=original)
        parts = m.as_parts()
        assert parts == original

    def test_str_content_is_not_multimodal(self):
        m = Message(role="user", content="plain text")
        assert m.is_multimodal() is False

    def test_text_only_list_is_not_multimodal(self):
        m = Message(role="user", content=[TextContent(text="a"), TextContent(text="b")])
        assert m.is_multimodal() is False

    def test_image_content_is_multimodal(self):
        m = Message(role="user", content=[
            TextContent(text="Describe this"),
            ImageContent(url="data:image/png;base64,abc="),
        ])
        assert m.is_multimodal() is True

    def test_audio_content_is_multimodal(self):
        m = Message(role="user", content=[
            AudioContent(data="SGVsbG8=", format="wav"),
        ])
        assert m.is_multimodal() is True

    def test_mixed_all_types_is_multimodal(self):
        m = Message(role="user", content=[
            TextContent(text="Analyze this audio and image"),
            ImageContent(url="https://x.com/img.png"),
            AudioContent(data="SGVsbG8=", format="mp3"),
        ])
        assert m.is_multimodal() is True

    def test_as_parts_empty_list(self):
        m = Message(role="user", content=[])
        assert m.as_parts() == []

    def test_empty_list_is_not_multimodal(self):
        m = Message(role="user", content=[])
        assert m.is_multimodal() is False


# ---------------------------------------------------------------------------
# Azure formatting function tests (_format_part, _format_content, _format_message)
# ---------------------------------------------------------------------------

class TestFormatPart:
    def test_text_content(self):
        result = _format_part(TextContent(text="hello"))
        assert result == {"type": "text", "text": "hello"}

    def test_image_content_auto_detail(self):
        result = _format_part(ImageContent(url="https://x.com/img.png"))
        assert result == {
            "type": "image_url",
            "image_url": {"url": "https://x.com/img.png", "detail": "auto"},
        }

    def test_image_content_high_detail(self):
        result = _format_part(ImageContent(url="data:image/png;base64,abc=", detail="high"))
        assert result["image_url"]["detail"] == "high"

    def test_audio_content(self):
        result = _format_part(AudioContent(data="SGVsbG8=", format="wav"))
        assert result == {
            "type": "input_audio",
            "input_audio": {"data": "SGVsbG8=", "format": "wav"},
        }

    def test_unknown_type_raises(self):
        class WeirdPart:
            pass
        with pytest.raises(TypeError, match="Unknown ContentPart"):
            _format_part(WeirdPart())  # type: ignore


class TestFormatContent:
    def test_str_passthrough(self):
        result = _format_content("plain text")
        assert result == "plain text"

    def test_list_converted_to_api_format(self):
        parts = [
            TextContent(text="Describe this"),
            ImageContent(url="https://x.com/img.png", detail="low"),
        ]
        result = _format_content(parts)
        assert isinstance(result, list)
        assert result[0] == {"type": "text", "text": "Describe this"}
        assert result[1]["type"] == "image_url"
        assert result[1]["image_url"]["url"] == "https://x.com/img.png"

    def test_empty_list(self):
        result = _format_content([])
        assert result == []


class TestFormatMessage:
    def test_str_content_message(self):
        m = Message(role="user", content="hello")
        result = _format_message(m)
        assert result == {"role": "user", "content": "hello"}

    def test_multimodal_message(self):
        m = Message(role="user", content=[
            TextContent(text="What is this image?"),
            ImageContent(url="https://x.com/img.png"),
        ])
        result = _format_message(m)
        assert result["role"] == "user"
        assert isinstance(result["content"], list)
        assert len(result["content"]) == 2
        assert result["content"][0] == {"type": "text", "text": "What is this image?"}
        assert result["content"][1]["type"] == "image_url"

    def test_system_message(self):
        m = Message(role="system", content="You are helpful.")
        result = _format_message(m)
        assert result["role"] == "system"
        assert result["content"] == "You are helpful."


# ---------------------------------------------------------------------------
# Cache key consistency tests (multimodal)
# ---------------------------------------------------------------------------

class TestMultimodalCacheKey:
    """Confirms that multimodal content is correctly reflected in cache keys."""

    def _make_key(self, messages):
        from cadenza.adapters.caching import _llm_cache_key
        return _llm_cache_key("test-model", messages, {})

    def test_same_multimodal_gives_same_key(self):
        msgs = [Message(role="user", content=[
            TextContent(text="hi"),
            ImageContent(url="data:image/png;base64,abc="),
        ])]
        assert self._make_key(msgs) == self._make_key(msgs)

    def test_different_image_url_gives_different_key(self):
        m1 = [Message(role="user", content=[ImageContent(url="https://x.com/a.png")])]
        m2 = [Message(role="user", content=[ImageContent(url="https://x.com/b.png")])]
        assert self._make_key(m1) != self._make_key(m2)

    def test_str_vs_text_content_gives_different_key(self):
        """str 'hello' and [TextContent('hello')] should have different cache keys."""
        m_str = [Message(role="user", content="hello")]
        m_list = [Message(role="user", content=[TextContent(text="hello")])]
        assert self._make_key(m_str) != self._make_key(m_list)

    def test_different_audio_format_gives_different_key(self):
        m1 = [Message(role="user", content=[AudioContent(data="abc=", format="wav")])]
        m2 = [Message(role="user", content=[AudioContent(data="abc=", format="mp3")])]
        assert self._make_key(m1) != self._make_key(m2)
