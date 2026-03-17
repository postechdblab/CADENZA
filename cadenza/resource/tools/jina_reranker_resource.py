"""Jina Reranker v2 multilingual cross-encoder resource.

jinaai/jina-reranker-v2-base-multilingual is a 278M-parameter cross-encoder
optimised for multilingual passage reranking.  It outperforms ms-marco-MiniLM
on non-English queries and covers function-calling, text-to-SQL, and code tasks.

Key advantages over ms-marco-MiniLM-L6-v2:
- Multilingual (no language restriction)
- 1024-token context window
- Better generalisation across retrieval domains

Model: jinaai/jina-reranker-v2-base-multilingual
"""
import logging
from typing import Any, List, Type

from pydantic import Field

from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import TextRanking

logger = logging.getLogger(__name__)


class JinaRerankerInput(DictCompatibleModel):
    query: str = Field(
        ...,
        description="The search query to score documents against.",
    )
    document: str = Field(
        ...,
        description="Candidate passage or document to be scored for relevance.",
    )


class JinaRerankerOutput(DictCompatibleModel):
    score: float = Field(
        ...,
        description=(
            "Relevance score. Higher values indicate greater relevance. "
            "Comparable across calls with the same model."
        ),
    )


class JinaRerankerResource(BaseResource[JinaRerankerInput, JinaRerankerOutput]):
    """Jina Reranker v2 multilingual cross-encoder for passage reranking.

    Scores (query, document) pairs for relevance.  Suitable for reranking
    retrieved passages after a first-stage dense or BM25 retrieval.
    Supports 100+ languages with a 1024-token context window.
    """

    task_spec = TextRanking.Reranking.multilingual

    def __init__(
        self,
        name: str = "jinaai/jina-reranker-v2-base-multilingual",
        resource_manager: Any = None,
    ) -> None:
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[JinaRerankerInput]:
        return JinaRerankerInput

    @property
    def output_schema(self) -> Type[JinaRerankerOutput]:
        return JinaRerankerOutput

    @property
    def base_description(self) -> str:
        return (
            "Jina Reranker v2 multilingual cross-encoder (278M parameters). "
            "Scores (query, document) pairs for relevance reranking across 100+ languages "
            "with a 1024-token context window. Outperforms English-only ms-marco models "
            "on multilingual and domain-specific retrieval tasks."
        )

    def _load_model(self) -> Any:
        from sentence_transformers import CrossEncoder

        device_str = f"cuda:{self.device}" if self.device >= 0 else "cpu"
        logger.info(f"[{self.name}] Loading Jina Reranker CrossEncoder on {device_str}...")
        return CrossEncoder(
            self.name,
            device=device_str,
            trust_remote_code=True,
            max_length=1024,
        )

    def _predict_batch_impl(self, inputs: List[JinaRerankerInput]) -> List[JinaRerankerOutput]:
        pairs = [[inp.query, inp.document] for inp in inputs]

        scores = self._model.predict(
            pairs,
            batch_size=len(inputs),
            show_progress_bar=False,
            convert_to_numpy=True,
        )

        return [JinaRerankerOutput(score=float(s)) for s in scores]
