from typing import List, Type, Any
from pydantic import Field
from sentence_transformers import CrossEncoder

from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import TextRanking

import logging
logger = logging.getLogger(__name__)

class CrossEncoderInput(DictCompatibleModel):
    query: str = Field(..., description="The search query.")
    document: str = Field(..., description="The candidate document or passage to be scored.")

class CrossEncoderOutput(DictCompatibleModel):
    score: float = Field(..., description="Relevance score. Higher means more relevant.")

class MsMarcoMiniLmL6V2Resource(BaseResource[CrossEncoderInput, CrossEncoderOutput]):
    task_spec = TextRanking.Reranking.default

    def __init__(self, name="cross-encoder/ms-marco-MiniLM-L6-v2", resource_manager=None):
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[CrossEncoderInput]:
        return CrossEncoderInput

    @property
    def output_schema(self) -> Type[CrossEncoderOutput]:
        return CrossEncoderOutput

    @property
    def base_description(self) -> str:
        return (
            "Cross-Encoder for MS Marco (MiniLM-L6-v2). "
            "Performs re-ranking by scoring the relevance of a (query, document) pair. "
            "Ideal for refining search results from a vector store."
        )

    def _load_model(self) -> Any:
        device_str = f"cuda:{self.device}" if self.device >= 0 else "cpu"
        logger.info(f"[{self.name}] Loading CrossEncoder on {device_str}...")
        return CrossEncoder(self.name, device=device_str)

    def _predict_batch_impl(self, inputs: List[CrossEncoderInput]) -> List[CrossEncoderOutput]:
        pairs = [[inp.query, inp.document] for inp in inputs]
        
        scores = self._model.predict(
            pairs, 
            batch_size=len(inputs), 
            show_progress_bar=False,
            convert_to_numpy=True
        )

        return [CrossEncoderOutput(score=float(s)) for s in scores]