"""CLIP image embedding resource.

Encodes images into dense semantic vectors using the CLIP ViT-B/32 image encoder.
The resulting embeddings capture visual semantics and are comparable across images
(e.g. for image similarity search or clustering).

Model: openai/clip-vit-base-patch32  (output dim=512)
"""
import logging
from typing import Any, List, Type

import torch
from pydantic import Field
from transformers import CLIPProcessor, CLIPModel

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
        description="L2-normalised CLIP image embedding vector (dim=512 for ViT-B/32).",
    )
    dimension: int = Field(512, description="Embedding dimensionality.")


class ClipImageEmbeddingResource(BaseResource[ClipImageEmbedInput, ClipImageEmbedOutput]):
    """Semantic image embedding via CLIP ViT-B/32 image encoder.

    Unlike metadata-text heuristics, these embeddings capture true visual semantics:
    two images of cats will be near each other in embedding space regardless of colour
    or resolution.  Compatible with CLIP text embeddings for cross-modal retrieval.
    """

    task_spec = ImageEmbedding.clip

    def __init__(self, name: str = "openai/clip-vit-base-patch32", resource_manager: Any = None) -> None:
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
            "CLIP image encoder: maps images to 512-dimensional semantic embedding vectors. "
            "Captures visual content, enabling image similarity search, clustering, and "
            "cross-modal retrieval (comparable with CLIP text embeddings)."
        )

    @classmethod
    def get_variants(cls):
        return {
            ImageEmbedding.clip: cls(name="openai/clip-vit-base-patch32"),
        }

    def _load_model(self) -> Any:
        logger.info(f"[{self.name}] Loading CLIP model & processor on device {self.device}...")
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
