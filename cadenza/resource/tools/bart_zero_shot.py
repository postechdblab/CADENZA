import logging
from typing import List, Dict, Type, Any, Optional
from collections import defaultdict
from pydantic import BaseModel, Field
from transformers import pipeline
from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import TextClassification

logger = logging.getLogger(__name__)

class BartZeroShotInput(DictCompatibleModel):
    text: str = Field(
        ..., 
        description="The text sequence to classify."
    )
    candidate_labels: List[str] = Field(
        ..., 
        description="A list of possible labels for the text (e.g., ['urgent', 'not urgent', 'spam'])."
    )
    multi_label: bool = Field(
        False, 
        description="Set to True if the text can belong to multiple categories at once."
    )

class BartZeroShotOutput(DictCompatibleModel):
    """Output containing the best predicted label and full score distribution."""
    
    top_label: str = Field(
        ..., 
        description="The label with the highest confidence score."
    )
    top_score: float = Field(
        ..., 
        description="Confidence score of the top label (0.0 - 1.0)."
    )
    all_scores: Dict[str, float] = Field(
        ..., 
        description="Dictionary mapping all candidate labels to their confidence scores."
    )

class BartZeroShotResource(BaseResource[BartZeroShotInput, BartZeroShotOutput]):
    task_spec = TextClassification.ZeroShot.default

    def __init__(self, name="MoritzLaurer/deberta-v3-large-zeroshot-v2.0", resource_manager=None):
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[BartZeroShotInput]:
        return BartZeroShotInput

    @property
    def output_schema(self) -> Type[BartZeroShotOutput]:
        return BartZeroShotOutput

    @property
    def base_description(self) -> str:
        return (
            "Universal Zero-Shot Text Classification tool based on BART-Large-MNLI. "
            "Can classify text into ANY user-provided labels without additional training. "
            "Effective for topic classification, emotion detection, intent recognition, etc."
        )

    def _load_model(self) -> Any:
        logger.info(f"[{self.name}] Loading Zero-Shot pipeline on device {self.device}...")
        
        return pipeline(
            "zero-shot-classification",
            model=self.name,
            device=self.device
        )

    # HF pipeline ``batch_size`` controls per-call GPU mini-batches.
    # Passing ``batch_size=len(texts)`` (the original implementation)
    # effectively asks DeBERTa-v3-large to score ~100k texts × N labels
    # in a single forward pass — which either OOMs or grinds for hours
    # without a single progress log (see cars Q10, 96,319 inputs hung
    # the run before any output rows landed). Cap to 32 so each batch
    # fits on a single GPU and the pipeline streams steadily.
    _SUB_BATCH = 32

    def _predict_batch_impl(self, inputs: List[BartZeroShotInput]) -> List[BartZeroShotOutput]:
        groups = defaultdict(list)
        for idx, inp in enumerate(inputs):
            key = (tuple(inp.candidate_labels), inp.multi_label)
            groups[key].append((idx, inp.text))

        results = [None] * len(inputs)

        for (labels, multi_label), items in groups.items():
            indices = [i for i, _ in items]
            texts = [t for _, t in items]

            batch_outputs = self._model(
                texts,
                candidate_labels=list(labels),
                multi_label=multi_label,
                batch_size=self._SUB_BATCH,
            )
            
            if isinstance(batch_outputs, dict):
                batch_outputs = [batch_outputs]

            for idx, res in zip(indices, batch_outputs):
                res_labels = res['labels']
                res_scores = res['scores']
                score_map = {l: s for l, s in zip(res_labels, res_scores)}

                results[idx] = BartZeroShotOutput(
                    top_label=res_labels[0],
                    top_score=res_scores[0],
                    all_scores=score_map
                )

        return results