from typing import List, Type, Any
from pydantic import Field
from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import TokenClassification
import logging

# Lazy import to avoid hard dependency error
try:
    from fastcoref import FCoref
except ImportError:
    FCoref = None

logger = logging.getLogger(__name__)

# --- Data Schema ---

class CorefCluster(DictCompatibleModel):
    id: int = Field(..., description="Cluster ID.")
    mentions: List[str] = Field(..., description="List of mention strings in this cluster.")
    spans: List[List[int]] = Field(..., description="List of character start/end indices [(start, end), ...].")

class CorefInput(DictCompatibleModel):
    text: str = Field(
        ..., 
        description="English text to resolve coreferences."
    )

class CorefOutput(DictCompatibleModel):
    clusters: List[CorefCluster] = Field(
        ..., 
        description="Resolved coreference clusters."
    )
    coref_text: str = Field(
        ...,
        description="Text with mentions replaced by their main representative (optional)."
    )

# --- Resource Implementation ---

class SpanBertCorefResource(BaseResource[CorefInput, CorefOutput]):
    task_spec = TokenClassification.Coref.default

    def __init__(self, name="biu-nlp/f-coref", resource_manager=None):
        # User requested SpanBERT, so we default to the best SpanBERT-based coref model
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[CorefInput]:
        return CorefInput

    @property
    def output_schema(self) -> Type[CorefOutput]:
        return CorefOutput

    @property
    def base_description(self) -> str:
        return (
            "SpanBERT-Large based Coreference Resolution model using FastCoref. "
            "Identifies expressions referring to the same entity in a text and clusters them. "
            "Essential for understanding context in long documents."
        )

    def _load_model(self) -> Any:
        if FCoref is None:
            raise ImportError("Please install 'fastcoref' to use SpanBertCorefResource.")

        logger.info(f"[{self.name}] Loading FastCoref (SpanBERT) on {self.device}...")
        
        # device map: 'cuda:0' -> 'cuda:0', 'cpu' -> 'cpu'
        return FCoref(model_name_or_path=self.name, device=self.device)

    def _predict_batch_impl(self, inputs: List[CorefInput]) -> List[CorefOutput]:
        texts = [i.text for i in inputs]
        
        # FastCoref predict method handles batching
        # returns list of CorefResult objects
        preds = self._model.predict(texts=texts)

        outputs = []
        for pred in preds:
            clusters_out = []
            
            # pred.get_clusters() returns list of list of strings (mentions)
            # pred.get_clusters(as_strings=False) returns spans (start, end)
            
            mention_clusters = pred.get_clusters(as_strings=True)
            span_clusters = pred.get_clusters(as_strings=False)
            
            for idx, (mentions, spans) in enumerate(zip(mention_clusters, span_clusters)):
                clusters_out.append(CorefCluster(
                    id=idx,
                    mentions=mentions,
                    spans=spans
                ))
            
            # Optional: Get text with clusters resolved (e.g. "Obama said he..." -> "Obama said Obama...")
            # Not natively supported by simple method, but can be useful. 
            # We leave it as original text or placeholder for now.
            
            outputs.append(CorefOutput(
                clusters=clusters_out,
                coref_text="" # Placeholder or implement custom replacement logic if needed
            ))
            
        return outputs