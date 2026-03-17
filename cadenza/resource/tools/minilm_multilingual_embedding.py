import torch
from typing import List, Type, Any
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModel
from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import TextEmbedding
import logging
logger = logging.getLogger(__name__)

class EmbeddingInput(DictCompatibleModel):
    text: str = Field(
        ..., 
        description="The sentence or paragraph to embed. Supports 50+ languages."
    )

class EmbeddingOutput(DictCompatibleModel):
    embedding: List[float] = Field(
        ..., 
        description="The 384-dimensional dense vector representation of the text."
    )
    dimension: int = Field(
        384, 
        description="The dimension of the embedding vector."
    )

class MultilingualEmbeddingResource(BaseResource[EmbeddingInput, EmbeddingOutput]):
    task_spec = TextEmbedding.multilingual

    def __init__(self, name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", resource_manager=None):
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[EmbeddingInput]:
        return EmbeddingInput

    @property
    def output_schema(self) -> Type[EmbeddingOutput]:
        return EmbeddingOutput

    @property
    def base_description(self) -> str:
        return (
            "Multilingual Sentence Embedding model. "
            "Maps sentences & paragraphs to a 384-dimensional dense vector space. "
            "Useful for clustering, semantic search, and similarity matching."
        )

    def _load_model(self) -> Any:
        logger.info(f"[{self.name}] Loading embedding model on device {self.device}...")
        
        tokenizer = AutoTokenizer.from_pretrained(self.name)
        model = AutoModel.from_pretrained(self.name)
        
        if self.device >= 0:
            model = model.to(self.device)
            
        return {"tokenizer": tokenizer, "model": model}

    def _mean_pooling(self, model_output, attention_mask):
        token_embeddings = model_output[0] 
        
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        
        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

    def _predict_batch_impl(self, inputs: List[EmbeddingInput]) -> List[EmbeddingOutput]:
        tokenizer = self._model["tokenizer"]
        model = self._model["model"]
        
        sentences = [i.text for i in inputs]
        
        encoded_input = tokenizer(
            sentences, 
            padding=True, 
            truncation=True, 
            return_tensors='pt'
        )
        
        if self.device >= 0:
            encoded_input = {k: v.to(self.device) for k, v in encoded_input.items()}

        with torch.no_grad():
            model_output = model(**encoded_input)

        sentence_embeddings = self._mean_pooling(model_output, encoded_input['attention_mask'])
        
        embeddings_list = sentence_embeddings.cpu().tolist()

        outputs = []
        for emb in embeddings_list:
            outputs.append(EmbeddingOutput(
                embedding=emb,
                dimension=len(emb)
            ))
            
        return outputs