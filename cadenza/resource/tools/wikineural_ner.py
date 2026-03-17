from typing import List, Type, Any
from pydantic import BaseModel, Field
from transformers import pipeline
from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import TokenClassification
import logging
logger = logging.getLogger(__name__)

class NerEntity(DictCompatibleModel):
    entity_group: str = Field(..., description="The type of the entity (e.g., PER, LOC, ORG, MISC).")
    score: float = Field(..., description="Confidence score.")
    word: str = Field(..., description="The detected text span.")
    start: int = Field(..., description="Start index in the original text.")
    end: int = Field(..., description="End index in the original text.")

class NerInput(DictCompatibleModel):
    text: str = Field(
        ..., 
        description="Text to analyze. Supports 9 languages (de, en, es, fr, it, nl, pl, pt, ru)."
    )

class NerOutput(DictCompatibleModel):
    entities: List[NerEntity] = Field(
        ..., 
        description="List of detected named entities in the text."
    )

class WikiNeuralNerResource(BaseResource[NerInput, NerOutput]):
    task_spec = TokenClassification.NER.multilingual

    def __init__(self, name="Babelscape/wikineural-multilingual-ner", resource_manager=None):
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[NerInput]:
        return NerInput

    @property
    def output_schema(self) -> Type[NerOutput]:
        return NerOutput

    @property
    def base_description(self) -> str:
        return (
            "Multilingual Named Entity Recognition (NER) model. "
            "Detects entities like Persons (PER), Locations (LOC), Organizations (ORG), and Miscellaneous (MISC). "
            "Supports 9 languages including English, German, Spanish, French, and Russian."
        )

    def _load_model(self) -> Any:
        logger.info(f"[{self.name}] Loading NER pipeline on device {self.device}...")
        
        return pipeline(
            "ner",
            model=self.name,
            device=self.device,
            aggregation_strategy="simple"
        )

    def _predict_batch_impl(self, inputs: List[NerInput]) -> List[NerOutput]:
        texts = [i.text for i in inputs]
        
        results = self._model(texts, batch_size=len(texts))

        outputs = []
        for res_list in results:
            entities = []
            for item in res_list:
                entities.append(NerEntity(
                    entity_group=item['entity_group'],
                    score=item['score'],
                    word=item['word'],
                    start=item['start'],
                    end=item['end']
                ))
            outputs.append(NerOutput(entities=entities))
            
        return outputs