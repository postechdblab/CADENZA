import logging
from typing import List, Dict, Type, Any
from pydantic import BaseModel, Field
from transformers import pipeline
from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import TextClassification

logger = logging.getLogger(__name__)

class GoEmotionsInput(DictCompatibleModel):
    text: str = Field(
        ..., 
        description="The English text to analyze for fine-grained emotions."
    )

class GoEmotionsOutput(DictCompatibleModel):
    """
    Output containing the detected emotions.
    Since this is a multi-label model, multiple emotions can be active at once.
    """
    top_label: str = Field(
        ..., 
        description="The single emotion with the highest confidence score."
    )
    top_score: float = Field(
        ..., 
        description="Confidence score of the top emotion."
    )
    active_emotions: Dict[str, float] = Field(
        ..., 
        description="Dictionary of all detected emotions (usually 28 classes) and their scores. Useful for checking specific emotions like 'annoyance'."
    )

class GoEmotionsResource(BaseResource[GoEmotionsInput, GoEmotionsOutput]):
    task_spec = TextClassification.Emotion.go

    def __init__(self, name="SamLowe/roberta-base-go_emotions", resource_manager=None):
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[GoEmotionsInput]:
        return GoEmotionsInput

    @property
    def output_schema(self) -> Type[GoEmotionsOutput]:
        return GoEmotionsOutput

    @property
    def base_description(self) -> str:
        return (
            "Fine-grained Emotion Classification model based on RoBERTa. "
            "Detects 28 distinct emotions including 'annoyance', 'disapproval', 'remorse', 'confusion', 'joy', etc. "
            "Ideal for detecting subtle nuances like frustration (mapped to annoyance/disapproval) or customer sentiment."
        )

    def _load_model(self) -> Any:
        logger.info(f"[{self.name}] Loading GoEmotions pipeline on device {self.device}...")
        
        return pipeline(
            "text-classification",
            model=self.name,
            device=self.device,
            top_k=None
        )

    def _predict_batch_impl(self, inputs: List[GoEmotionsInput]) -> List[GoEmotionsOutput]:
        texts = [i.text for i in inputs]
        
        results = self._model(texts, batch_size=len(texts))

        outputs = []
        for res_list in results:
            score_map = {item['label']: item['score'] for item in res_list}
            
            top_item = max(res_list, key=lambda x: x['score'])
            
            outputs.append(GoEmotionsOutput(
                top_label=top_item['label'],
                top_score=top_item['score'],
                active_emotions=score_map
            ))
            
        return outputs