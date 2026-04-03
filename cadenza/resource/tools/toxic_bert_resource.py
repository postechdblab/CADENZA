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

    def __init__(self, name="s-nlp/roberta_toxicity_classifier", resource_manager=None):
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
            "Toxicity classification using RoBERTa trained on Jigsaw datasets (~2M samples). "
            "Binary classification: toxic vs neutral. AUC 0.98. "
            "Essential for content moderation and data cleaning."
        )

    def _load_model(self) -> Any:
        logger.info(f"[{self.name}] Loading toxicity classifier on device {self.device}...")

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
            score_map = {item['label'].upper(): item['score'] for item in res_list}
            toxic_score = score_map.get("TOXIC", 0.0)
            is_toxic_flag = toxic_score > 0.5
            top_label = "TOXIC" if is_toxic_flag else "NON_TOXIC"

            outputs.append(ToxicBertOutput(
                is_toxic=is_toxic_flag,
                top_label=top_label,
                scores=score_map
            ))

        return outputs