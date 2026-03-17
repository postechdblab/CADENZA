import logging
from typing import List, Type, Any, Dict
from pydantic import BaseModel, Field
from transformers import pipeline
from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import TextClassification

logger = logging.getLogger(__name__)

class ToxicBertInput(DictCompatibleModel):
    text: str = Field(
        ..., 
        description="The English text or comment to analyze for toxicity."
    )

class ToxicBertOutput(DictCompatibleModel):
    """
    Output containing toxicity scores for 6 categories.
    """
    is_toxic: bool = Field(
        ..., 
        description="True if the highest toxicity score exceeds 0.5 (or user-defined threshold)."
    )
    top_label: str = Field(
        ...,
        description="The specific type of toxicity with the highest score (e.g., 'insult', 'obscene')."
    )
    scores: Dict[str, float] = Field(
        ..., 
        description="Dictionary of scores for all 6 categories: 'toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate'."
    )

class ToxicBertResource(BaseResource[ToxicBertInput, ToxicBertOutput]):
    task_spec = TextClassification.Toxic.default

    def __init__(self, name="unitary/toxic-bert", resource_manager=None):
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[ToxicBertInput]:
        return ToxicBertInput

    @property
    def output_schema(self) -> Type[ToxicBertOutput]:
        return ToxicBertOutput

    @property
    def base_description(self) -> str:
        return (
            "Toxic Comment Classification model based on BERT. "
            "Detects 6 types of toxicity: toxic, severe_toxic, obscene, threat, insult, and identity_hate. "
            "Essential for content moderation and data cleaning."
        )

    def _load_model(self) -> Any:
        logger.info(f"[{self.name}] Loading Toxic-BERT pipeline on device {self.device}...")
        
        return pipeline(
            "text-classification",
            model=self.name,
            device=self.device,
            top_k=None,
            truncation=True
        )

    def _predict_batch_impl(self, inputs: List[ToxicBertInput]) -> List[ToxicBertOutput]:
        texts = [i.text for i in inputs]
        
        results = self._model(texts, batch_size=len(texts))

        outputs = []
        for res_list in results:
            score_map = {item['label']: item['score'] for item in res_list}
            
            top_item = max(res_list, key=lambda x: x['score'])
            
            is_toxic_flag = top_item['score'] > 0.5
            
            outputs.append(ToxicBertOutput(
                is_toxic=is_toxic_flag,
                top_label=top_item['label'],
                scores=score_map
            ))
            
        return outputs