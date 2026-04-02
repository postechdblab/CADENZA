from typing import List, Type, Any
from pydantic import Field
from transformers import pipeline
from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import TokenClassification

import logging
logger = logging.getLogger(__name__)

class DiseaseNerInput(DictCompatibleModel):
    text: str = Field(..., description="Clinical text to extract disease entities from.")

class DiseaseEntity(DictCompatibleModel):
    entity_group: str = Field(..., description="Entity type (e.g., DISEASE).")
    word: str = Field(..., description="Extracted disease name.")
    score: float = Field(..., description="Confidence score.")
    start: int = Field(..., description="Start character index in the text.")
    end: int = Field(..., description="End character index in the text.")

class DiseaseNerOutput(DictCompatibleModel):
    entities: List[DiseaseEntity] = Field(..., description="List of detected disease entities.")

class OpenMedDiseaseNerResource(BaseResource[DiseaseNerInput, DiseaseNerOutput]):
    task_spec = TokenClassification.NER.disease

    def __init__(self, name="OpenMed/OpenMed-NER-DiseaseDetect-BioMed-335M", resource_manager=None):
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[DiseaseNerInput]:
        return DiseaseNerInput

    @property
    def output_schema(self) -> Type[DiseaseNerOutput]:
        return DiseaseNerOutput

    @property
    def base_description(self) -> str:
        return (
            "Specialized Disease Entity Recognition model trained on the BC5CDR dataset. "
            "Optimized for high-precision extraction of disease names from clinical texts "
            "and biomedical literature."
        )

    def _load_model(self) -> Any:
        logger.info(f"[{self.name}] Loading OpenMed Disease NER pipeline on device {self.device}...")
        return pipeline(
            "ner",
            model=self.name,
            tokenizer=self.name,
            device=self.device,
            aggregation_strategy="simple"
        )

    def _predict_batch_impl(self, inputs: List[DiseaseNerInput]) -> List[DiseaseNerOutput]:
        texts = [i.text for i in inputs]
        
        results = self._model(texts, batch_size=len(texts))

        outputs = []
        for res_list in results:
            entities = []
            for item in res_list:
                entities.append(DiseaseEntity(
                    entity_group=item['entity_group'],
                    word=item['word'],
                    score=float(item['score']),
                    start=item['start'],
                    end=item['end']
                ))
            outputs.append(DiseaseNerOutput(entities=entities))
            
        return outputs