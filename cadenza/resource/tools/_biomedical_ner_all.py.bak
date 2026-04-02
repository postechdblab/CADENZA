from typing import List, Type, Any
from pydantic import Field
from transformers import pipeline
from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import TokenClassification

import logging
logger = logging.getLogger(__name__)

class BioNerInput(DictCompatibleModel):
    text: str = Field(..., description="The medical text to analyze.")

class EntityItem(DictCompatibleModel):
    entity_group: str = Field(..., description="The category of the extracted entity (e.g., Diagnostic_procedure, Symptom_sign).")
    word: str = Field(..., description="The extracted entity text.")
    score: float = Field(..., description="Confidence score of the extraction.")

class BioNerOutput(DictCompatibleModel):
    entities: List[EntityItem] = Field(..., description="List of biomedical entities extracted from the text.")

class BiomedicalNerResource(BaseResource[BioNerInput, BioNerOutput]):
    task_spec = TokenClassification.NER.biomedical

    def __init__(self, name="d4data/biomedical-ner-all", resource_manager=None):
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[BioNerInput]:
        return BioNerInput

    @property
    def output_schema(self) -> Type[BioNerOutput]:
        return BioNerOutput

    @property
    def base_description(self) -> str:
        return (
            "Biomedical Named Entity Recognition (NER) tool trained on Maccrobat. "
            "Extracts 107 different types of clinical entities such as symptoms, "
            "diagnoses, and biological structures from text."
        )

    def _load_model(self) -> Any:
        logger.info(f"[{self.name}] Loading BioNER pipeline on device {self.device}...")
        return pipeline(
            "ner",
            model=self.name,
            tokenizer=self.name,
            device=self.device,
            aggregation_strategy="simple"
        )

    def _predict_batch_impl(self, inputs: List[BioNerInput]) -> List[BioNerOutput]:
        texts = [i.text for i in inputs]
        
        results = self._model(texts, batch_size=len(texts))

        outputs = []
        for res_list in results:
            entities = []
            for item in res_list:
                entities.append(EntityItem(
                    entity_group=item['entity_group'],
                    word=item['word'],
                    score=float(item['score'])
                ))
            outputs.append(BioNerOutput(entities=entities))
            
        return outputs