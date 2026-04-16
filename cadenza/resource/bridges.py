"""Adapter → Resource bridge.

Wraps the LLMAdapter / EmbeddingAdapter registered in ClientRegistry
with a predict_batch(df) → df interface.

Usage example:
    registry = ClientRegistry()
    registry.register_llm("gpt-4o", my_azure_adapter)

    rm = ResourceManager(registry=registry)
    tool = rm.get("gpt-4o")
    df = pd.DataFrame({"text": ["Hello"]})
    result = tool.predict_batch(df)   # result["response"]
"""
from __future__ import annotations

import base64
import io
import logging
from typing import Any, List, Optional, Type

from pydantic import Field

from cadenza.adapters.content_types import ImageContent, TextContent
from cadenza.adapters.protocol import EmbeddingAdapter, LLMAdapter
from cadenza.adapters.types import Message
from cadenza.resource.base_resource import BaseAPIResource, DictCompatibleModel

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# LLM Bridge
# ---------------------------------------------------------------------------


class LLMResourceInput(DictCompatibleModel):
    model_config = {"arbitrary_types_allowed": True}
    text: str = Field(default="", description="User prompt text to send to the LLM.")
    prompt: str = Field(default="", description="Operator-prepared prompt (takes priority over text).")
    system_message: str = Field(default="", description="Optional system message for the LLM.")
    image: Any = Field(default=None, description="Optional image (PIL Image, bytes, or URL string) for vision LLMs.")


class LLMResourceOutput(DictCompatibleModel):
    response: str = Field(..., description="Generated text response from the LLM.")


class LLMAdapterResource(BaseAPIResource[LLMResourceInput, LLMResourceOutput]):
    """Wraps the LLMAdapter from ClientRegistry with a predict_batch(df) interface.

    Input DataFrame column: text (str)
    Output DataFrame column: response (str)
    """

    def __init__(self, adapter: LLMAdapter) -> None:
        super().__init__(name=adapter.model)
        self._adapter = adapter
        # The adapter is already ready, so mark initialization as complete immediately
        self._model = adapter
        self._is_initialized = True
        # Accumulate usage (adapter populates Usage.cost)
        self._accumulated_cost_usd: float = 0.0
        self._accumulated_prompt_tokens: int = 0
        self._accumulated_completion_tokens: int = 0
        self._accumulated_estimated_latency: float = 0.0
        self._accumulated_runtime_seconds: float = 0.0

    @property
    def input_schema(self) -> Type[LLMResourceInput]:
        return LLMResourceInput

    @property
    def output_schema(self) -> Type[LLMResourceOutput]:
        return LLMResourceOutput

    @property
    def base_description(self) -> str:
        return (
            f"LLM adapter resource wrapping '{self.name}'. "
            "Accepts a 'text' prompt and returns a 'response' from the language model."
        )

    def _load_model(self) -> Any:
        # Already assigned in __init__, so return as-is
        return self._adapter

    @staticmethod
    def _image_to_data_uri(img: Any) -> Optional[str]:
        """Convert PIL Image, bytes, or URL string to a base64 data URI."""
        if img is None:
            return None
        # PIL Image
        if hasattr(img, "save") and hasattr(img, "mode"):
            buf = io.BytesIO()
            # Convert to RGB if needed (RGBA, L, etc.)
            if img.mode not in ("RGB",):
                img = img.convert("RGB")
            img.save(buf, format="JPEG", quality=85)
            b64 = base64.b64encode(buf.getvalue()).decode()
            return f"data:image/jpeg;base64,{b64}"
        # Raw bytes
        if isinstance(img, (bytes, bytearray)):
            b64 = base64.b64encode(img).decode()
            return f"data:image/png;base64,{b64}"
        # URL string (http:// or data:)
        if isinstance(img, str) and (img.startswith("http") or img.startswith("data:")):
            return img
        # Local file path (e.g. from LOTUS ImageArray)
        if isinstance(img, str):
            import os
            if os.path.isfile(img):
                try:
                    from PIL import Image as PILImage
                    pil_img = PILImage.open(img).convert("RGB")
                    pil_img.thumbnail((512, 512))
                    buf = io.BytesIO()
                    pil_img.save(buf, format="JPEG", quality=85)
                    b64 = base64.b64encode(buf.getvalue()).decode()
                    return f"data:image/jpeg;base64,{b64}"
                except Exception:
                    pass
        return None

    def _predict_batch_impl(
        self, inputs: List[LLMResourceInput]
    ) -> List[LLMResourceOutput]:
        batch = []
        for inp in inputs:
            user_text = inp.prompt if inp.prompt else inp.text
            messages: list[Message] = []
            if inp.system_message:
                messages.append(Message(role="system", content=inp.system_message))

            # Build multimodal message if image is present
            image_uri = self._image_to_data_uri(inp.image)
            if image_uri is not None:
                parts = [
                    ImageContent(url=image_uri, detail="low"),
                    TextContent(text=user_text),
                ]
                messages.append(Message(role="user", content=parts))
            else:
                messages.append(Message(role="user", content=user_text))

            batch.append(messages)
        result = self._adapter.generate(batch)
        # Accumulate the Usage.cost populated by the adapter (adapter owns pricing)
        self._accumulated_cost_usd += result.usage.cost
        self._accumulated_prompt_tokens += result.usage.prompt_tokens
        self._accumulated_completion_tokens += result.usage.completion_tokens
        # Accumulate estimated production latency from cache layer
        self._accumulated_estimated_latency += result.usage.estimated_latency_sec
        return [LLMResourceOutput(response=r) for r in result.outputs]


# ---------------------------------------------------------------------------
# Embedding Bridge
# ---------------------------------------------------------------------------


class EmbResourceInput(DictCompatibleModel):
    text: str = Field(..., description="Text to embed.")


class EmbResourceOutput(DictCompatibleModel):
    embedding: List[float] = Field(
        ..., description="Dense vector embedding of the input text."
    )


class EmbeddingAdapterResource(BaseAPIResource[EmbResourceInput, EmbResourceOutput]):
    """Wraps the EmbeddingAdapter from ClientRegistry with a predict_batch(df) interface.

    Input DataFrame column: text (str)
    Output DataFrame column: embedding (list[float])
    """

    def __init__(self, adapter: EmbeddingAdapter) -> None:
        super().__init__(name=adapter.model)
        self._adapter = adapter
        self._model = adapter
        self._is_initialized = True
        # Accumulate usage (adapter populates Usage.cost)
        self._accumulated_cost_usd: float = 0.0
        self._accumulated_prompt_tokens: int = 0
        self._accumulated_completion_tokens: int = 0
        self._accumulated_estimated_latency: float = 0.0

    @property
    def input_schema(self) -> Type[EmbResourceInput]:
        return EmbResourceInput

    @property
    def output_schema(self) -> Type[EmbResourceOutput]:
        return EmbResourceOutput

    @property
    def base_description(self) -> str:
        return (
            f"Embedding adapter resource wrapping '{self.name}'. "
            "Accepts a 'text' input and returns an 'embedding' vector."
        )

    def _load_model(self) -> Any:
        return self._adapter

    def _predict_batch_impl(
        self, inputs: List[EmbResourceInput]
    ) -> List[EmbResourceOutput]:
        texts = [inp.text for inp in inputs]
        result = self._adapter.embed(texts)
        # Accumulate the Usage.cost populated by the adapter
        self._accumulated_cost_usd += result.usage.cost
        self._accumulated_prompt_tokens += result.usage.prompt_tokens
        self._accumulated_completion_tokens += result.usage.completion_tokens
        self._accumulated_estimated_latency += result.usage.estimated_latency_sec
        return [EmbResourceOutput(embedding=emb) for emb in result.embeddings]
