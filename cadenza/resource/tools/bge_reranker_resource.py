"""
BGE Reranker v2 M3 — domain-agnostic cross-encoder for text pair scoring.

Replaces task-specific cross-encoders (stsb-roberta for STS,
ms-marco-MiniLM for reranking) with a single general-purpose model
that works well across domains.

Model: BAAI/bge-reranker-v2-m3
"""
from typing import List, Type, Any

import logging

from pydantic import Field
from sentence_transformers import CrossEncoder

from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import TextRanking

logger = logging.getLogger(__name__)


class PairScoreInput(DictCompatibleModel):
    sentence1: str = Field(..., description="First text.")
    sentence2: str = Field(..., description="Second text.")


class PairScoreOutput(DictCompatibleModel):
    similarity_score: float = Field(..., description="Relevance score in [0, 1].")


class BgeRerankerResource(BaseResource[PairScoreInput, PairScoreOutput]):
    """Domain-agnostic cross-encoder using BGE Reranker v2 M3.

    Scores text pairs on a [0, 1] scale. Works well for cross-domain
    matching (e.g., product descriptions vs support tickets) unlike
    task-specific models (STS, MS MARCO).
    """

    task_spec = TextRanking.STS.default

    def __init__(
        self,
        name: str = "BAAI/bge-reranker-v2-m3",
        resource_manager: Any = None,
    ) -> None:
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[PairScoreInput]:
        return PairScoreInput

    @property
    def output_schema(self) -> Type[PairScoreOutput]:
        return PairScoreOutput

    @property
    def base_description(self) -> str:
        return (
            "Domain-agnostic cross-encoder (BGE Reranker v2 M3). "
            "Scores the semantic relevance of two texts on a 0–1 scale. "
            "Works across diverse domains without task-specific fine-tuning."
        )

    def _load_model(self) -> Any:
        device_str = f"cuda:{self.device}" if self.device >= 0 else "cpu"
        logger.info(f"[{self.name}] Loading BGE Reranker on {device_str}...")
        return CrossEncoder(self.name, device=device_str)

    def _predict_batch_impl(
        self, inputs: List[PairScoreInput]
    ) -> List[PairScoreOutput]:
        pairs = [[inp.sentence1, inp.sentence2] for inp in inputs]

        raw_scores = self._model.predict(
            pairs,
            batch_size=len(inputs),
            show_progress_bar=False,
            convert_to_numpy=True,
        )

        # BGE reranker outputs raw logits; sigmoid to [0, 1]
        import numpy as np
        scores = 1.0 / (1.0 + np.exp(-np.array(raw_scores)))

        return [
            PairScoreOutput(similarity_score=round(float(s), 6))
            for s in scores
        ]
