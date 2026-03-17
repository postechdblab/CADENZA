"""BGE-M3 multilingual text embedding resource.

BGE-M3 (BAAI General Embedding — Multi-Lingual, Multi-Functionality, Multi-Granularity)
is a state-of-the-art embedding model supporting:
- 100+ languages
- Up to 8192 token context (vs 512 for MiniLM)
- Dense retrieval (this resource), with sparse and ColBERT modes also available

MTEB ranking: Top-tier multilingual embedding model (2024).

Model: BAAI/bge-m3  (570M parameters, 1024-dim output)
"""
import logging
from typing import Any, List, Type

import torch
import torch.nn.functional as F
from pydantic import Field
from transformers import AutoModel, AutoTokenizer

from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import TextEmbedding

logger = logging.getLogger(__name__)


class BgeM3Input(DictCompatibleModel):
    text: str = Field(
        ...,
        description=(
            "Text to embed. Supports 100+ languages and documents up to 8192 tokens. "
            "For query-document retrieval, prefix queries with 'Represent this sentence: '."
        ),
    )


class BgeM3Output(DictCompatibleModel):
    embedding: List[float] = Field(
        ...,
        description="1024-dimensional L2-normalised dense embedding vector.",
    )
    dimension: int = Field(1024, description="Embedding dimensionality.")


class BgeM3EmbeddingResource(BaseResource[BgeM3Input, BgeM3Output]):
    """BGE-M3 multilingual dense text embeddings.

    Covers 100+ languages and 8192-token contexts.  Significantly more capable
    than MiniLM-L6 (384-dim, 512 tokens) for cross-lingual and long-document
    retrieval tasks.
    """

    task_spec = TextEmbedding.bge_m3

    def __init__(
        self,
        name: str = "BAAI/bge-m3",
        resource_manager: Any = None,
    ) -> None:
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[BgeM3Input]:
        return BgeM3Input

    @property
    def output_schema(self) -> Type[BgeM3Output]:
        return BgeM3Output

    @property
    def base_description(self) -> str:
        return (
            "BGE-M3 multilingual text embedding (1024-dim, 8192 token context, 100+ languages). "
            "State-of-the-art dense retrieval embedding for semantic search, clustering, "
            "and cross-lingual tasks. Significantly outperforms smaller MiniLM models "
            "on long documents and non-English text."
        )

    def _load_model(self) -> Any:
        logger.info(f"[{self.name}] Loading BGE-M3 tokenizer & model on device {self.device}...")
        tokenizer = AutoTokenizer.from_pretrained(self.name)
        model = AutoModel.from_pretrained(self.name)
        if self.device >= 0:
            model = model.to(self.device)
        return {"tokenizer": tokenizer, "model": model}

    @staticmethod
    def _cls_pooling(model_output) -> torch.Tensor:
        """BGE models use CLS token as the sentence representation."""
        return model_output.last_hidden_state[:, 0]

    def _predict_batch_impl(self, inputs: List[BgeM3Input]) -> List[BgeM3Output]:
        tokenizer = self._model["tokenizer"]
        model = self._model["model"]

        sentences = [inp.text for inp in inputs]

        encoded = tokenizer(
            sentences,
            padding=True,
            truncation=True,
            max_length=8192,
            return_tensors="pt",
        )

        if self.device >= 0:
            encoded = {k: v.to(self.device) for k, v in encoded.items()}

        with torch.no_grad():
            model_output = model(**encoded)

        # CLS pooling + L2 normalisation (BGE recommended)
        embeddings = self._cls_pooling(model_output)
        embeddings = F.normalize(embeddings, p=2, dim=1)

        embeddings_list = embeddings.cpu().tolist()

        return [
            BgeM3Output(embedding=emb, dimension=len(emb))
            for emb in embeddings_list
        ]
