"""Extractive Question Answering resource.

Given a context passage and a question, extracts the answer span directly
from the context. Fine-tuned on SQuAD 2.0 (handles unanswerable questions).
"""
import logging
from typing import Any, List, Optional, Type

from pydantic import Field

from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import QuestionAnswering

logger = logging.getLogger(__name__)


class ExtractiveQAInput(DictCompatibleModel):
    context: str = Field(
        ...,
        description=(
            "The passage of text that contains (or may contain) the answer. "
            "Can be a paragraph, document excerpt, or article snippet."
        ),
    )
    question: str = Field(
        ...,
        description="The natural language question to answer based on the context.",
    )


class ExtractiveQAOutput(DictCompatibleModel):
    answer: str = Field(
        ...,
        description=(
            "The extracted answer span from the context. "
            "Empty string if the model determines the question is unanswerable."
        ),
    )
    score: float = Field(
        ...,
        description="Confidence score (0.0–1.0) for the extracted answer.",
    )
    start: int = Field(
        ...,
        description="Character start index of the answer span within the context.",
    )
    end: int = Field(
        ...,
        description="Character end index (exclusive) of the answer span within the context.",
    )


class ExtractiveQAResource(BaseResource[ExtractiveQAInput, ExtractiveQAOutput]):
    """Extractive Question Answering using DeBERTa-v3-large fine-tuned on SQuAD 2.0.

    Locates and extracts answer spans directly from a provided context passage.
    Handles unanswerable questions (returns empty answer with low score).
    """

    def __init__(
        self,
        name: str = "deepset/deberta-v3-large-squad2",
        resource_manager: Any = None,
    ) -> None:
        super().__init__(name, resource_manager)

    @classmethod
    def get_variants(cls):
        return {
            QuestionAnswering.extractive: cls(name="deepset/deberta-v3-large-squad2"),
            QuestionAnswering.tiny:       cls(name="deepset/tinyroberta-squad2"),
        }

    @property
    def input_schema(self) -> Type[ExtractiveQAInput]:
        return ExtractiveQAInput

    @property
    def output_schema(self) -> Type[ExtractiveQAOutput]:
        return ExtractiveQAOutput

    @property
    def base_description(self) -> str:
        return (
            "Extractive Question Answering tool based on DeBERTa-v3-large fine-tuned on SQuAD 2.0. "
            "Given a context passage and a question, locates and extracts the answer span "
            "directly from the text. Handles unanswerable questions gracefully."
        )

    def _load_model(self) -> Any:
        from transformers import pipeline  # type: ignore[import-untyped]

        logger.info(f"[{self.name}] Loading Extractive QA pipeline on device {self.device}...")
        return pipeline(
            "question-answering",
            model=self.name,
            device=self.device,
        )

    def _predict_batch_impl(
        self, inputs: List[ExtractiveQAInput]
    ) -> List[ExtractiveQAOutput]:
        # Build QA input dicts for the pipeline
        qa_inputs = [
            {"question": inp.question, "context": inp.context}
            for inp in inputs
        ]

        results = self._model(qa_inputs)

        # pipeline returns a single dict for a single item; normalise to list
        if isinstance(results, dict):
            results = [results]

        outputs: List[ExtractiveQAOutput] = []
        for result in results:
            outputs.append(
                ExtractiveQAOutput(
                    answer=result.get("answer", ""),
                    score=float(result.get("score", 0.0)),
                    start=int(result.get("start", 0)),
                    end=int(result.get("end", 0)),
                )
            )

        return outputs
