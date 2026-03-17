from typing import List, Type, Any
from pydantic import BaseModel, Field
from transformers import pipeline
from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import TextClassification

import logging
logger = logging.getLogger(__name__)

class TwitterSentimentInput(DictCompatibleModel):
    text: str = Field(
        ..., 
        description="The English text or tweet to analyze."
    )

class TwitterSentimentOutput(DictCompatibleModel):
    label: str = Field(
        ..., 
        description="Sentiment label: Negative, Neutral, or Positive"
    )
    score: float = Field(
        ..., 
        description="Confidence score between 0.0 and 1.0"
    )

class TwitterSentimentResource(BaseResource[TwitterSentimentInput, TwitterSentimentOutput]):
    task_spec = TextClassification.Sentiment.twitter

    def __init__(self, name="cardiffnlp/twitter-roberta-base-sentiment-latest", resource_manager=None):
        super().__init__(name, resource_manager)
        
        self.label_map = {
            "LABEL_0": "Negative",
            "LABEL_1": "Neutral",
            "LABEL_2": "Positive",
            "0": "Negative",
            "1": "Neutral",
            "2": "Positive"
        }

    @property
    def input_schema(self) -> Type[TwitterSentimentInput]:
        return TwitterSentimentInput

    @property
    def output_schema(self) -> Type[TwitterSentimentOutput]:
        return TwitterSentimentOutput

    @property
    def base_description(self) -> str:
        return (
            "A robust sentiment analysis tool optimized for social media text (tweets). "
            "Trained on ~124M tweets. Classifies text into Negative, Neutral, or Positive."
        )

    def _preprocess(self, text: str) -> str:
        new_text = []
        for t in text.split(" "):
            t = '@user' if t.startswith('@') and len(t) > 1 else t
            t = 'http' if t.startswith('http') else t
            new_text.append(t)
        return " ".join(new_text)

    def _load_model(self) -> Any:
        logger.info(f"[{self.name}] Loading pipeline on device {self.device}...")
        return pipeline(
            "sentiment-analysis",
            model=self.name,
            device=self.device,
            truncation=True,
            max_length=512
        )

    def _predict_batch_impl(self, inputs: List[TwitterSentimentInput]) -> List[TwitterSentimentOutput]:
        processed_texts = [self._preprocess(i.text) for i in inputs]
        
        results = self._model(processed_texts, batch_size=len(inputs))

        outputs = []
        for res in results:
            raw_label = res['label']
            
            final_label = self.label_map.get(raw_label, raw_label)
            
            outputs.append(TwitterSentimentOutput(
                label=final_label,
                score=res['score']
            ))
            
        return outputs