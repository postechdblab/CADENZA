from typing import List, Type, Any
from pydantic import BaseModel, Field
from transformers import pipeline
from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import TextClassification

import logging
logger = logging.getLogger(__name__)

class EmotionInput(DictCompatibleModel):
    text: str = Field(
        ..., 
        description="The English text to analyze for emotions (e.g., 'I am so happy!')."
    )

class EmotionOutput(DictCompatibleModel):
    label: str = Field(
        ..., 
        description="The predicted emotion: anger, disgust, fear, joy, neutral, sadness, or surprise."
    )
    score: float = Field(
        ..., 
        description="Confidence score of the prediction (0.0 - 1.0)."
    )

class EmotionEnglishResource(BaseResource[EmotionInput, EmotionOutput]):
    task_spec = TextClassification.Emotion.default

    def __init__(self, name="j-hartmann/emotion-english-distilroberta-base", resource_manager=None):
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[EmotionInput]:
        return EmotionInput

    @property
    def output_schema(self) -> Type[EmotionOutput]:
        return EmotionOutput

    @property
    def base_description(self) -> str:
        return (
            "Classifies English text into 7 emotions: anger, disgust, fear, joy, neutral, sadness, surprise. "
            "Based on DistilRoBERTa, fine-tuned on 6 diverse datasets."
        )

    def _load_model(self) -> Any:
        logger.info(f"[{self.name}] Loading pipeline on device {self.device}...")
        return pipeline(
            "text-classification",
            model=self.name,
            device=self.device,
            truncation=True,
            max_length=512,
            top_k=1
        )

    def _predict_batch_impl(self, inputs: List[EmotionInput]) -> List[EmotionOutput]:
        texts = [i.text for i in inputs]
        
        results = self._model(texts, batch_size=len(texts))

        outputs = []
        for res in results:
            if isinstance(res, list):
                top_result = res[0]
            else:
                top_result = res

            outputs.append(EmotionOutput(
                label=top_result['label'],
                score=top_result['score']
            ))
            
        return outputs