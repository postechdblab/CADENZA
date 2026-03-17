from typing import List, Type, Any
from pydantic import BaseModel, Field
from transformers import pipeline
from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import TokenClassification
import logging
logger = logging.getLogger(__name__)

class BertNerEntity(DictCompatibleModel):
    entity_group: str = Field(..., description="Entity type: PER (Person), ORG (Organization), LOC (Location), MISC (Miscellaneous).")
    score: float = Field(..., description="Confidence score.")
    word: str = Field(..., description="The detected entity text.")
    start: int = Field(..., description="Start index in the original text.")
    end: int = Field(..., description="End index in the original text.")

class BertNerInput(DictCompatibleModel):
    text: str = Field(
        ..., 
        description="English text to extract named entities from."
    )

class BertNerOutput(DictCompatibleModel):
    entities: List[BertNerEntity] = Field(
        ..., 
        description="List of extracted named entities."
    )

class BertNerResource(BaseResource[BertNerInput, BertNerOutput]):
    task_spec = TokenClassification.NER.default

    def __init__(self, name="dslim/bert-base-NER", resource_manager=None):
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[BertNerInput]:
        return BertNerInput

    @property
    def output_schema(self) -> Type[BertNerOutput]:
        return BertNerOutput

    @property
    def base_description(self) -> str:
        return (
            "Standard English Named Entity Recognition (NER) model based on BERT. "
            "Identifies four entity types: Persons (PER), Organizations (ORG), Locations (LOC), and Miscellaneous (MISC). "
            "Trained on the CoNLL-2003 dataset."
        )

    def _load_model(self) -> Any:
        logger.info(f"[{self.name}] Loading BERT NER pipeline on device {self.device}...")
        
        return pipeline(
            "ner",
            model=self.name,
            device=self.device,
            aggregation_strategy="simple"
        )

    def _predict_batch_impl(self, inputs: List[BertNerInput]) -> List[BertNerOutput]:
        texts = [i.text for i in inputs]
        
        results = self._model(texts, batch_size=len(texts))

        outputs = []
        for res_list in results:
            entities = []
            for item in res_list:
                entities.append(BertNerEntity(
                    entity_group=item['entity_group'],
                    score=item['score'],
                    word=item['word'],
                    start=item['start'],
                    end=item['end']
                ))
            outputs.append(BertNerOutput(entities=entities))
            
        return outputs