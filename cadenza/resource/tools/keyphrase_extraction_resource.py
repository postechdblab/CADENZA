"""Keyphrase extraction resource.

Uses KBIR (Keyphrase Boundary Infilling with Replacement) fine-tuned on
the OpenKP dataset (148K real web documents). Extracts key phrases from
open-domain text via a token-classification (NER-style B-KEY / I-KEY) approach.
"""
import logging
from typing import Any, Dict, List, Type

from pydantic import Field

from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import TokenClassification

logger = logging.getLogger(__name__)


class KeyphraseExtractionInput(DictCompatibleModel):
    text: str = Field(
        ...,
        description=(
            "The document or passage to extract keyphrases from. "
            "Works best with scientific abstracts, news articles, and technical documents."
        ),
    )


class KeyphraseExtractionOutput(DictCompatibleModel):
    keyphrases: List[str] = Field(
        ...,
        description="List of extracted keyphrases, ordered by their first appearance in the text.",
    )
    scores: List[float] = Field(
        ...,
        description=(
            "Confidence scores corresponding to each extracted keyphrase "
            "(averaged over the B/I tokens that form the phrase)."
        ),
    )


class KeyphraseExtractionResource(BaseResource[KeyphraseExtractionInput, KeyphraseExtractionOutput]):
    """Keyphrase extraction using KBIR fine-tuned on the OpenKP dataset.

    Identifies and extracts key phrases from open-domain text using NER-style
    token classification (B-KEY / I-KEY tags). Useful for automatic metadata
    generation, document indexing, tag suggestion, and text mining.
    """

    task_spec = TokenClassification.Keyphrase.default

    def __init__(
        self,
        name: str = "ml6team/keyphrase-extraction-kbir-openkp",
        resource_manager: Any = None,
    ) -> None:
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[KeyphraseExtractionInput]:
        return KeyphraseExtractionInput

    @property
    def output_schema(self) -> Type[KeyphraseExtractionOutput]:
        return KeyphraseExtractionOutput

    @property
    def base_description(self) -> str:
        return (
            "Keyphrase extraction tool using KBIR fine-tuned on the OpenKP web document dataset. "
            "Identifies and extracts key phrases from open-domain text via token classification. "
            "Useful for automatic tagging, document indexing, and metadata generation."
        )

    def _load_model(self) -> Any:
        from transformers import pipeline  # type: ignore[import-untyped]

        logger.info(
            f"[{self.name}] Loading keyphrase extraction pipeline on device {self.device}..."
        )
        return pipeline(
            "token-classification",
            model=self.name,
            device=self.device,
            aggregation_strategy="first",
        )

    def _predict_batch_impl(
        self, inputs: List[KeyphraseExtractionInput]
    ) -> List[KeyphraseExtractionOutput]:
        outputs: List[KeyphraseExtractionOutput] = []

        for inp in inputs:
            token_results = self._model(inp.text)

            # Collect KEY-tagged spans and their average scores.
            # With aggregation_strategy="first", results already have 'word' and 'score' fields.
            keyphrases: List[str] = []
            scores: List[float] = []
            seen: Dict[str, bool] = {}

            for entity in token_results:
                # Filter to KEY entities only (label may be 'KEY' or 'B-KEY' depending on model)
                entity_group = entity.get("entity_group", entity.get("entity", ""))
                if "KEY" not in entity_group.upper():
                    continue

                word: str = entity.get("word", "").strip()
                score: float = float(entity.get("score", 0.0))

                if word and word not in seen:
                    keyphrases.append(word)
                    scores.append(score)
                    seen[word] = True

            outputs.append(
                KeyphraseExtractionOutput(keyphrases=keyphrases, scores=scores)
            )

        return outputs
