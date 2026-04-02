"""Semantic Textual Similarity (STS) cross-encoder resource.

Uses a RoBERTa-large cross-encoder fine-tuned on the STS Benchmark to
produce fine-grained similarity scores for sentence pairs. More accurate
than bi-encoder approaches because both sentences are processed jointly.
"""
import logging
from typing import Any, List, Type

from pydantic import Field

from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import TextRanking

logger = logging.getLogger(__name__)


class StsSimilarityInput(DictCompatibleModel):
    sentence1: str = Field(
        ...,
        description="The first sentence or short passage.",
    )
    sentence2: str = Field(
        ...,
        description="The second sentence or short passage to compare against sentence1.",
    )


class StsSimilarityOutput(DictCompatibleModel):
    similarity_score: float = Field(
        ...,
        description=(
            "Semantic similarity score between sentence1 and sentence2, "
            "normalised to the range [0.0, 1.0]. "
            "1.0 = semantically identical, 0.0 = completely unrelated."
        ),
    )


class StsCrossEncoderResource(BaseResource[StsSimilarityInput, StsSimilarityOutput]):
    """Semantic Textual Similarity using a RoBERTa-large cross-encoder.

    Scores the semantic similarity between two sentences on a continuous scale
    (0.0 – 1.0). Unlike bi-encoders, the cross-encoder processes both sentences
    jointly, yielding higher accuracy at the cost of pairwise inference.
    Ideal for reranking, duplicate detection, and paraphrase identification.
    """

    task_spec = TextRanking.STS.default

    def __init__(
        self,
        name: str = "cross-encoder/stsb-roberta-large",
        resource_manager: Any = None,
    ) -> None:
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[StsSimilarityInput]:
        return StsSimilarityInput

    @property
    def output_schema(self) -> Type[StsSimilarityOutput]:
        return StsSimilarityOutput

    @property
    def base_description(self) -> str:
        return (
            "Semantic Textual Similarity (STS) tool using a RoBERTa-large cross-encoder. "
            "Scores the semantic similarity of two sentences on a 0–1 scale. "
            "More accurate than bi-encoder similarity for reranking, deduplication, "
            "and paraphrase detection tasks."
        )

    def _load_model(self) -> Any:
        from transformers import pipeline  # type: ignore[import-untyped]

        logger.info(
            f"[{self.name}] Loading STS cross-encoder pipeline on device {self.device}..."
        )
        # Cross-encoder STS models use text-classification with a regression head
        return pipeline(
            "text-classification",
            model=self.name,
            device=self.device,
            function_to_apply="none",  # raw logit output; we normalise manually
        )

    def _predict_batch_impl(
        self, inputs: List[StsSimilarityInput]
    ) -> List[StsSimilarityOutput]:
        # The cross-encoder pipeline accepts pairs as (text, text_pair)
        pairs = [
            {"text": inp.sentence1, "text_pair": inp.sentence2}
            for inp in inputs
        ]

        results = self._model(pairs)

        if isinstance(results, dict):
            results = [results]

        outputs: List[StsSimilarityOutput] = []
        for result in results:
            raw_score = float(result.get("score", 0.0))

            # STS Benchmark scores are in [0, 5]; normalise to [0, 1].
            # cross-encoder/stsb-roberta-large outputs values in that range.
            normalised = max(0.0, min(1.0, raw_score / 5.0))
            outputs.append(StsSimilarityOutput(similarity_score=round(normalised, 6)))

        return outputs
