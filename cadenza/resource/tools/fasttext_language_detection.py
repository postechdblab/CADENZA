"""FastText language identification resource (217 languages).

Facebook's fastText lid218e model identifies the language of a text snippet
across 217 languages — far broader than XLM-RoBERTa's 20-language model.

Language codes follow BCP-47 / ISO 639-1 conventions.  The model is tiny
(~900 KB) and runs on CPU in microseconds per query.

Model: facebook/fasttext-language-identification (lid218e variant)
"""
import logging
import os
import re
from typing import Any, List, Optional, Type

from pydantic import Field

from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import TextClassification

logger = logging.getLogger(__name__)

_MODEL_FILENAME = "model.bin"
_HF_REPO_ID = "facebook/fasttext-language-identification"


class FasttextLangInput(DictCompatibleModel):
    text: str = Field(
        ...,
        description="Text snippet to identify the language of. Can be a sentence or short paragraph.",
    )
    top_k: int = Field(
        1,
        description="Number of top language predictions to return (1–10).",
    )


class LanguagePrediction(DictCompatibleModel):
    language: str = Field(
        ...,
        description="BCP-47 language code (e.g., 'en', 'fr', 'zh', 'ar').",
    )
    score: float = Field(
        ...,
        description="Confidence score (0.0–1.0) for this language prediction.",
    )


class FasttextLangOutput(DictCompatibleModel):
    predictions: List[LanguagePrediction] = Field(
        ...,
        description="Language predictions sorted by confidence score (highest first).",
    )
    language: str = Field(
        ...,
        description="Top-1 predicted language code.",
    )
    score: float = Field(
        ...,
        description="Top-1 confidence score.",
    )


class FasttextLanguageDetectionResource(BaseResource[FasttextLangInput, FasttextLangOutput]):
    """FastText language identification across 217 languages.

    Uses Facebook's lid218e model for fast, lightweight language detection.
    Supports 217 languages vs. 20 for XLM-RoBERTa and runs on CPU in < 1 ms.
    Useful for routing multilingual text to language-specific models.
    """

    task_spec = TextClassification.LanguageDetection.multilingual

    def __init__(
        self,
        name: str = _HF_REPO_ID,
        resource_manager: Any = None,
    ) -> None:
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[FasttextLangInput]:
        return FasttextLangInput

    @property
    def output_schema(self) -> Type[FasttextLangOutput]:
        return FasttextLangOutput

    @property
    def base_description(self) -> str:
        return (
            "FastText language identification supporting 217 languages. "
            "Extremely fast (< 1 ms per query on CPU). Returns BCP-47 language codes "
            "with confidence scores. Useful for routing multilingual content to "
            "language-specific processing pipelines."
        )

    def _load_model(self) -> Any:
        try:
            import fasttext  # type: ignore[import-untyped]
        except ImportError as e:
            raise ImportError(
                "fasttext is required for FasttextLanguageDetectionResource. "
                "Install it with: pip install fasttext-wheel"
            ) from e

        from huggingface_hub import hf_hub_download

        logger.info(f"[{self.name}] Downloading fastText lid218e model from HuggingFace...")
        model_path = hf_hub_download(
            repo_id=self.name,
            filename=_MODEL_FILENAME,
        )
        logger.info(f"[{self.name}] Loading fastText model from {model_path}...")
        # Suppress fasttext's verbose output
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            ft_model = fasttext.load_model(model_path)
        return ft_model

    @staticmethod
    def _clean_label(label: str) -> str:
        """Strip fastText's '__label__' prefix and normalise."""
        return re.sub(r"^__label__", "", label)

    def _predict_batch_impl(
        self, inputs: List[FasttextLangInput]
    ) -> List[FasttextLangOutput]:
        outputs: List[FasttextLangOutput] = []

        for inp in inputs:
            # fastText requires single-line input
            clean_text = inp.text.replace("\n", " ").strip()
            k = max(1, min(inp.top_k, 217))

            labels, scores = self._model.predict(clean_text, k=k)

            predictions = [
                LanguagePrediction(
                    language=self._clean_label(label),
                    score=round(float(score), 4),
                )
                for label, score in zip(labels, scores)
            ]

            outputs.append(
                FasttextLangOutput(
                    predictions=predictions,
                    language=predictions[0].language,
                    score=predictions[0].score,
                )
            )

        return outputs
