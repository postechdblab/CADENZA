from __future__ import annotations

from cadenza.adapters.protocol import EmbeddingAdapter, LLMAdapter
from cadenza.adapters.types import EmbedResult, GenerateResult, Message, Usage


def _chunked(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i : i + size]


class BatchingLLMAdapter:
    """
    Automatically splits batches that exceed max_batch_size and reassembles results in the original order.
    """

    def __init__(self, inner: LLMAdapter) -> None:
        self._inner = inner

    @property
    def model(self) -> str:
        return self._inner.model

    @property
    def max_batch_size(self) -> int:
        return self._inner.max_batch_size

    def generate(self, batch: list[list[Message]], **kwargs) -> GenerateResult:
        if not batch:
            return GenerateResult(outputs=[], usage=Usage(), model=self.model)

        outputs: list[str] = [""] * len(batch)
        total_usage = Usage()

        indexed = list(enumerate(batch))
        for chunk in _chunked(indexed, self.max_batch_size):
            indices = [i for i, _ in chunk]
            messages = [m for _, m in chunk]
            result = self._inner.generate(messages, **kwargs)
            for pos, idx in enumerate(indices):
                outputs[idx] = result.outputs[pos]
            total_usage += result.usage

        return GenerateResult(outputs=outputs, usage=total_usage, model=self.model)


class BatchingEmbeddingAdapter:
    """
    Automatically splits text lists that exceed max_batch_size and reassembles results in the original order.
    """

    def __init__(self, inner: EmbeddingAdapter) -> None:
        self._inner = inner

    @property
    def model(self) -> str:
        return self._inner.model

    @property
    def max_batch_size(self) -> int:
        return self._inner.max_batch_size

    def embed(self, texts: list[str], **kwargs) -> EmbedResult:
        if not texts:
            return EmbedResult(embeddings=[], usage=Usage(), model=self.model)

        embeddings: list[list[float]] = [[] for _ in range(len(texts))]
        total_usage = Usage()

        indexed = list(enumerate(texts))
        for chunk in _chunked(indexed, self.max_batch_size):
            indices = [i for i, _ in chunk]
            chunk_texts = [t for _, t in chunk]
            result = self._inner.embed(chunk_texts, **kwargs)
            for pos, idx in enumerate(indices):
                embeddings[idx] = result.embeddings[pos]
            total_usage += result.usage

        return EmbedResult(embeddings=embeddings, usage=total_usage, model=self.model)
