"""
GLiNER — Open-vocabulary Named Entity Recognition.

Model: urchade/gliner_large-v2.1
Unlike traditional NER (fixed PER/ORG/LOC/MISC), GLiNER accepts arbitrary
entity type labels at inference time, enabling zero-shot NER for any domain.

Input:  text + candidate_labels (list of entity type names)
Output: list of entities with label, text span, score
"""
from __future__ import annotations

import logging
from typing import Any, List, Type

from pydantic import Field

from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import TokenClassification

logger = logging.getLogger(__name__)


class GlinerNerEntity(DictCompatibleModel):
    label: str = Field(..., description="Entity type label (from candidate_labels).")
    text: str = Field(..., description="The detected text span.")
    score: float = Field(..., description="Confidence score.")
    start: int = Field(0, description="Start character index.")
    end: int = Field(0, description="End character index.")


class GlinerNerInput(DictCompatibleModel):
    text: str = Field(..., description="Text to analyze.")
    candidate_labels: List[str] = Field(
        ..., description="Entity type labels to detect (e.g. ['PERSON', 'DRUG', 'DISEASE'])."
    )


class GlinerNerOutput(DictCompatibleModel):
    entities: List[GlinerNerEntity] = Field(
        ..., description="List of detected named entities."
    )


# ``from __future__ import annotations`` defers evaluation of List[...]
# annotations, so Pydantic v2 treats them as forward refs and refuses
# to validate until ``model_rebuild()`` is called. Calling it at import
# time fixes the "is not fully defined" error that otherwise shows up
# the first time a caller does ``GlinerNerInput(**r)``.
GlinerNerInput.model_rebuild()
GlinerNerOutput.model_rebuild()


class GlinerNerResource(BaseResource[GlinerNerInput, GlinerNerOutput]):
    task_spec = TokenClassification.NER.gliner

    def __init__(self, name: str = "urchade/gliner_large-v2.1", resource_manager=None):
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[GlinerNerInput]:
        return GlinerNerInput

    @property
    def output_schema(self) -> Type[GlinerNerOutput]:
        return GlinerNerOutput

    @property
    def base_description(self) -> str:
        return (
            "Open-vocabulary Named Entity Recognition via GLiNER. "
            "Accepts arbitrary entity type labels at inference time, "
            "enabling zero-shot NER for any domain."
        )

    def _load_model(self) -> Any:
        from gliner import GLiNER
        logger.info("[%s] Loading GLiNER model on device %s...", self.name, self.device)
        model = GLiNER.from_pretrained(self.name)
        if self.device >= 0:
            import torch
            model = model.to(torch.device(f"cuda:{self.device}"))
        return model

    def _predict_batch_impl(self, inputs: List[GlinerNerInput]) -> List[GlinerNerOutput]:
        outputs = []
        for inp in inputs:
            # GLiNER predict_entities expects lowercase labels for best results
            raw_entities = self._model.predict_entities(
                inp.text, inp.candidate_labels
            )
            entities = [
                GlinerNerEntity(
                    label=e["label"],
                    text=e["text"],
                    score=e["score"],
                    start=e.get("start", 0),
                    end=e.get("end", 0),
                )
                for e in raw_entities
            ]
            outputs.append(GlinerNerOutput(entities=entities))
        return outputs
