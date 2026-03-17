from __future__ import annotations

from cadenza.adapters.protocol import EmbeddingAdapter, LLMAdapter


def _validate_llm_adapter(adapter: object) -> None:
    if not isinstance(getattr(adapter, "model", None), str):
        raise TypeError(
            f"{type(adapter).__name__} must have a 'model: str' attribute. Got: {getattr(adapter, 'model', '<missing>')!r}"
        )
    if not isinstance(getattr(adapter, "max_batch_size", None), int):
        raise TypeError(
            f"{type(adapter).__name__} must have a 'max_batch_size: int' attribute. Got: {getattr(adapter, 'max_batch_size', '<missing>')!r}"
        )
    if not callable(getattr(adapter, "generate", None)):
        raise TypeError(f"{type(adapter).__name__} must have a callable 'generate' method.")


def _validate_embedding_adapter(adapter: object) -> None:
    if not isinstance(getattr(adapter, "model", None), str):
        raise TypeError(
            f"{type(adapter).__name__} must have a 'model: str' attribute. Got: {getattr(adapter, 'model', '<missing>')!r}"
        )
    if not isinstance(getattr(adapter, "max_batch_size", None), int):
        raise TypeError(
            f"{type(adapter).__name__} must have a 'max_batch_size: int' attribute. Got: {getattr(adapter, 'max_batch_size', '<missing>')!r}"
        )
    if not callable(getattr(adapter, "embed", None)):
        raise TypeError(f"{type(adapter).__name__} must have a callable 'embed' method.")


class ClientRegistry:
    """
    Instance-based adapter registry.
    No global state — each instance maintains its own independent registration list.
    """

    def __init__(self) -> None:
        self._llm: dict[str, LLMAdapter] = {}
        self._embedding: dict[str, EmbeddingAdapter] = {}

    def register_llm(self, name: str, adapter: LLMAdapter) -> "ClientRegistry":
        _validate_llm_adapter(adapter)
        self._llm[name] = adapter
        return self

    def register_embedding(self, name: str, adapter: EmbeddingAdapter) -> "ClientRegistry":
        _validate_embedding_adapter(adapter)
        self._embedding[name] = adapter
        return self

    def get_llm(self, name: str) -> LLMAdapter:
        if name not in self._llm:
            raise KeyError(
                f"LLM adapter '{name}' is not registered. Available: {list(self._llm)}"
            )
        return self._llm[name]

    def get_embedding(self, name: str) -> EmbeddingAdapter:
        if name not in self._embedding:
            raise KeyError(
                f"Embedding adapter '{name}' is not registered. Available: {list(self._embedding)}"
            )
        return self._embedding[name]

    def llm_names(self) -> list[str]:
        return list(self._llm)

    def embedding_names(self) -> list[str]:
        return list(self._embedding)
