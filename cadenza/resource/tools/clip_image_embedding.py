"""SigLIP image embedding resource.

Encodes images into dense semantic vectors using the SigLIP-so400m image encoder.
The resulting embeddings capture visual semantics and are comparable across images
(e.g. for image similarity search or clustering).

Model: google/siglip-so400m-patch14-384  (output dim=1152)
"""
import logging
from typing import Any, List, Type

import torch
from pydantic import Field

from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import ImageEmbedding

logger = logging.getLogger(__name__)


class ClipImageEmbedInput(DictCompatibleModel):
    image: Any = Field(
        ...,
        description="Image to embed. Accepts URL string, file path, or PIL Image.",
    )


class ClipImageEmbedOutput(DictCompatibleModel):
    embedding: List[float] = Field(
        ...,
        description="L2-normalised image embedding vector.",
    )
    dimension: int = Field(0, description="Embedding dimensionality (set at runtime).")


class ClipImageEmbeddingResource(BaseResource[ClipImageEmbedInput, ClipImageEmbedOutput]):
    """Semantic image embedding via SigLIP-so400m image encoder.

    Captures true visual semantics: two images of cats will be near each other
    in embedding space regardless of colour or resolution.
    """

    task_spec = ImageEmbedding.clip

    def __init__(self, name: str = "google/siglip-so400m-patch14-384", resource_manager: Any = None) -> None:
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[ClipImageEmbedInput]:
        return ClipImageEmbedInput

    @property
    def output_schema(self) -> Type[ClipImageEmbedOutput]:
        return ClipImageEmbedOutput

    @property
    def base_description(self) -> str:
        return (
            "SigLIP image encoder: maps images to dense semantic embedding vectors. "
            "Captures visual content, enabling image similarity search, clustering, "
            "and cross-modal retrieval."
        )

    @classmethod
    def get_variants(cls):
        return {
            ImageEmbedding.clip: cls(name="google/siglip-so400m-patch14-384"),
        }

    def _load_model(self) -> Any:
        logger.info(f"[{self.name}] Loading image embedding model on device {self.device}...")
        if "siglip" in self.name.lower():
            from transformers import SiglipProcessor, SiglipModel
            processor = SiglipProcessor.from_pretrained(self.name)
            model = SiglipModel.from_pretrained(self.name)
        else:
            from transformers import CLIPProcessor, CLIPModel
            processor = CLIPProcessor.from_pretrained(self.name)
            model = CLIPModel.from_pretrained(self.name)
        if self.device >= 0:
            model = model.to(f"cuda:{self.device}")
        return {"model": model, "processor": processor}

    def _predict_batch_impl(self, inputs: List[ClipImageEmbedInput]) -> List[ClipImageEmbedOutput]:
        model = self._model["model"]
        processor = self._model["processor"]
        device = f"cuda:{self.device}" if self.device >= 0 else "cpu"

        images = [self._load_image(inp.image) for inp in inputs]
        processed = processor(images=images, return_tensors="pt", padding=True).to(device)

        with torch.no_grad():
            image_features = model.get_image_features(**processed)

        # L2-normalise so cosine similarity == dot product
        image_features = torch.nn.functional.normalize(image_features, p=2, dim=-1)

        outputs = []
        for vec in image_features:
            emb = vec.cpu().tolist()
            outputs.append(ClipImageEmbedOutput(embedding=emb, dimension=len(emb)))
        return outputs
