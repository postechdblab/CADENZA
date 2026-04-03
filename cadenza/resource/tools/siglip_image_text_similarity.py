"""SigLIP image-text cross-modal similarity resource.

Computes cosine similarity between an image and a text query using SigLIP.
Unlike zero-shot classification (which picks from fixed labels), this
returns a continuous relevance score for any image-text pair.

Model: google/siglip-so400m-patch14-384
"""
from __future__ import annotations

import logging
from typing import Any, List, Type

from pydantic import Field

from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import ImageTextSimilarity

logger = logging.getLogger(__name__)


class ImageTextSimInput(DictCompatibleModel):
    image: Any = Field(..., description="Image: URL, file path, or PIL Image.")
    query: str = Field(..., description="Text query to compare against the image.")


class ImageTextSimOutput(DictCompatibleModel):
    score: float = Field(..., description="Similarity score (0.0–1.0).")


class SigLIPImageTextSimilarityResource(
    BaseResource[ImageTextSimInput, ImageTextSimOutput]
):
    """Image-text cross-modal similarity using SigLIP-so400m.

    Returns a continuous similarity score between an image and a text query.
    Useful for image-text matching, cross-modal retrieval, and semantic join.
    """

    task_spec = ImageTextSimilarity.default

    def __init__(
        self,
        name: str = "google/siglip-so400m-patch14-384",
        resource_manager: Any = None,
    ) -> None:
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[ImageTextSimInput]:
        return ImageTextSimInput

    @property
    def output_schema(self) -> Type[ImageTextSimOutput]:
        return ImageTextSimOutput

    @property
    def base_description(self) -> str:
        return (
            "Image-text cross-modal similarity using SigLIP-so400m. "
            "Returns a relevance score (0–1) between an image and a text query. "
            "Useful for image-text matching, cross-modal retrieval, and semantic join."
        )

    def _load_model(self) -> Any:
        import torch
        from transformers import SiglipModel, SiglipProcessor

        logger.info("[%s] Loading SigLIP for image-text similarity...", self.name)
        processor = SiglipProcessor.from_pretrained(self.name)
        model = SiglipModel.from_pretrained(self.name)
        if self.device >= 0:
            model = model.to(torch.device(f"cuda:{self.device}"))
        return {"model": model, "processor": processor}

    def _predict_batch_impl(
        self, inputs: List[ImageTextSimInput]
    ) -> List[ImageTextSimOutput]:
        import torch

        model = self._model["model"]
        processor = self._model["processor"]
        device = f"cuda:{self.device}" if self.device >= 0 else "cpu"

        outputs: List[ImageTextSimOutput] = []
        for inp in inputs:
            image = self._load_image(inp.image)
            processed = processor(
                text=[inp.query],
                images=image,
                return_tensors="pt",
                padding=True,
            ).to(device)

            with torch.no_grad():
                result = model(**processed)

            # SigLIP: sigmoid gives independent probability
            score = torch.sigmoid(result.logits_per_image[0, 0]).item()
            outputs.append(ImageTextSimOutput(score=float(score)))

        return outputs
