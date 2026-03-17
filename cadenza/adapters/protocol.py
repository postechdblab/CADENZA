from __future__ import annotations

from typing import Protocol

from cadenza.adapters.types import EmbedResult, GenerateResult, Message


class LLMAdapter(Protocol):
    model: str
    max_batch_size: int

    def generate(self, batch: list[list[Message]], **kwargs) -> GenerateResult: ...


class EmbeddingAdapter(Protocol):
    model: str
    max_batch_size: int

    def embed(self, texts: list[str], **kwargs) -> EmbedResult: ...
