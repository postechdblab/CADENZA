from typing import List, Type, Any
from pydantic import BaseModel, Field
from transformers import pipeline
from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import TextClassification

import logging
logger = logging.getLogger(__name__)


class SentimentInput(DictCompatibleModel):
    text: str = Field(
        ..., 
        description="The text to analyze. Supports 23 languages including English, Korean, Chinese, Spanish, etc."
    )

class SentimentOutput(DictCompatibleModel):
    label: str = Field(
        ..., 
        description="Sentiment label: Very Negative, Negative, Neutral, Positive, Very Positive"
    )
    score: float = Field(
        ..., 
        description="Confidence score between 0.0 and 1.0"
    )

class MultilingualSentimentResource(BaseResource[SentimentInput, SentimentOutput]):
    task_spec = TextClassification.Sentiment.multilingual

    def __init__(self, name="tabularisai/multilingual-sentiment-analysis", resource_manager=None):
        super().__init__(name, resource_manager)
        
        self.id_to_label = {
            0: "Very Negative",
            1: "Negative",
            2: "Neutral",
            3: "Positive",
            4: "Very Positive"
        }

    @property
    def input_schema(self) -> Type[SentimentInput]:
        return SentimentInput

    @property
    def output_schema(self) -> Type[SentimentOutput]:
        return SentimentOutput

    @property
    def base_description(self) -> str:
        return (
            "A multilingual sentiment analysis tool supporting 23 languages. "
            "Classifies text into 5 sentiment levels (Very Negative to Very Positive). "
            "Ideal for social media analysis, customer feedback, and reviews."
        )

    def _load_model(self) -> Any:
        logger.info(f"[{self.name}] Loading pipeline on device {self.device}...")
        return pipeline(
            "text-classification",
            model=self.name,
            device=self.device,
            truncation=True,
            max_length=512
        )

    def _predict_batch_impl(self, inputs: List[SentimentInput]) -> List[SentimentOutput]:
        texts = [i.text for i in inputs]
        
        results = self._model(texts, batch_size=len(texts))

        outputs = []
        for res in results:
            if isinstance(res, list):
                res = res[0]
                
            raw_label = res['label']
            score = res['score']

            final_label = raw_label

            if raw_label.upper().startswith("LABEL_"):
                try:
                    idx = int(raw_label.split("_")[-1])
                    final_label = self.id_to_label.get(idx, raw_label)
                except ValueError:
                    pass
            
            outputs.append(SentimentOutput(label=final_label, score=score))
            
        return outputs