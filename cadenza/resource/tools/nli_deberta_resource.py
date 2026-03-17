import logging
from typing import List, Type, Any, Dict
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import TextClassification

logger = logging.getLogger(__name__)

class NliDebertaInput(DictCompatibleModel):
    premise: str = Field(
        ..., 
        description="The premise sentence (e.g., 'A man is eating pizza')."
    )
    hypothesis: str = Field(
        ..., 
        description="The hypothesis sentence to test against the premise (e.g., 'A man eats something')."
    )

class NliDebertaOutput(DictCompatibleModel):
    label: str = Field(
        ..., 
        description="The predicted logical relationship: 'contradiction', 'entailment', or 'neutral'."
    )
    scores: Dict[str, float] = Field(
        ..., 
        description="Confidence scores for each label: {'contradiction': ..., 'entailment': ..., 'neutral': ...}."
    )

class NliDebertaResource(BaseResource[NliDebertaInput, NliDebertaOutput]):
    task_spec = TextClassification.NLI.default

    def __init__(self, name="cross-encoder/nli-deberta-v3-large", resource_manager=None):
        super().__init__(name, resource_manager)
        self.tokenizer = None
        self.label_mapping = ['contradiction', 'entailment', 'neutral']

    @property
    def input_schema(self) -> Type[NliDebertaInput]:
        return NliDebertaInput

    @property
    def output_schema(self) -> Type[NliDebertaOutput]:
        return NliDebertaOutput

    @property
    def base_description(self) -> str:
        return (
            "Natural Language Inference (NLI) tool based on DeBERTa-v3 (Cross-Encoder). "
            "Determines the logical relationship between two sentences: 'entailment' (True), "
            "'contradiction' (False), or 'neutral'. Ideal for fact-checking and consistency verification."
        )

    def _load_model(self) -> Any:
        logger.info(f"[{self.name}] Loading NLI DeBERTa model and tokenizer on device {self.device}...")
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.name)
        model = AutoModelForSequenceClassification.from_pretrained(self.name)
        model.to(self.device)
        model.eval()
        return model

    def _predict_batch_impl(self, inputs: List[NliDebertaInput]) -> List[NliDebertaOutput]:
        premises = [i.premise for i in inputs]
        hypotheses = [i.hypothesis for i in inputs]
        
        features = self.tokenizer(
            premises, 
            hypotheses, 
            padding=True, 
            truncation=True, 
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            logits = self._model(**features).logits
            probs = torch.softmax(logits, dim=1).cpu().numpy()

        outputs = []
        for i in range(len(inputs)):
            row_probs = probs[i]
            max_idx = row_probs.argmax()
            score_map = {
                self.label_mapping[0]: float(row_probs[0]),
                self.label_mapping[1]: float(row_probs[1]),
                self.label_mapping[2]: float(row_probs[2])
            }
            
            outputs.append(NliDebertaOutput(
                label=self.label_mapping[max_idx],
                scores=score_map
            ))
            
        return outputs