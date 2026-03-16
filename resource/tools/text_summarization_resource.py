"""General-purpose text summarization resource.

Uses BART fine-tuned on CNN/DailyMail for abstractive summarization of
news articles, documents, and general text. For medical-domain summarization
use MedicalSummarizationResource instead.
"""
import logging
from typing import Any, List, Type

from pydantic import Field

from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import Summarization

logger = logging.getLogger(__name__)


class TextSummarizationInput(DictCompatibleModel):
    text: str = Field(
        ...,
        description=(
            "The text to summarize. Works best with news articles, blog posts, "
            "reports, and general documents. Input is automatically truncated "
            "to the model's maximum context length."
        ),
    )
    min_length: int = Field(
        30,
        description="Minimum number of tokens in the generated summary. Default is 30.",
    )
    max_length: int = Field(
        130,
        description="Maximum number of tokens in the generated summary. Default is 130.",
    )


class TextSummarizationOutput(DictCompatibleModel):
    summary_text: str = Field(
        ...,
        description="The abstractive summary generated from the input text.",
    )


class TextSummarizationResource(BaseResource[TextSummarizationInput, TextSummarizationOutput]):
    """General-purpose abstractive summarization using BART-large-CNN.

    Fine-tuned on the CNN/DailyMail dataset. Produces fluent, concise summaries
    of news articles and general documents. ROUGE-1: 42.95 on CNN/DailyMail.
    """

    task_spec = Summarization.default

    def __init__(
        self,
        name: str = "facebook/bart-large-cnn",
        resource_manager: Any = None,
    ) -> None:
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[TextSummarizationInput]:
        return TextSummarizationInput

    @property
    def output_schema(self) -> Type[TextSummarizationOutput]:
        return TextSummarizationOutput

    @property
    def base_description(self) -> str:
        return (
            "General-purpose abstractive text summarization using BART fine-tuned on CNN/DailyMail. "
            "Produces concise, fluent summaries of news articles, reports, and general documents. "
            "For medical text, prefer MedicalSummarizationResource."
        )

    def _load_model(self) -> Any:
        from transformers import pipeline  # type: ignore[import-untyped]

        logger.info(f"[{self.name}] Loading text summarization pipeline on device {self.device}...")
        return pipeline(
            "summarization",
            model=self.name,
            device=self.device,
        )

    def _predict_batch_impl(
        self, inputs: List[TextSummarizationInput]
    ) -> List[TextSummarizationOutput]:
        outputs: List[TextSummarizationOutput] = []

        for inp in inputs:
            result = self._model(
                inp.text,
                min_length=inp.min_length,
                max_length=inp.max_length,
                truncation=True,
                clean_up_tokenization_spaces=True,
            )
            summary = result[0]["summary_text"]
            outputs.append(TextSummarizationOutput(summary_text=summary))

        return outputs
