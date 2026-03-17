"""CLIP image-image similarity resource.

Encodes two images with CLIP ViT-B/32 and returns their cosine similarity.
"""
import logging
from typing import Any, List, Type

import numpy as np
from pydantic import Field

from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import ImageSimilarity

logger = logging.getLogger(__name__)


class ClipImageSimilarityInput(DictCompatibleModel):
    image1: Any = Field(..., description="First image: URL, file path, or PIL Image.")
    image2: Any = Field(..., description="Second image: URL, file path, or PIL Image.")


class ClipImageSimilarityOutput(DictCompatibleModel):
    score: float = Field(..., description="Cosine similarity in [0, 1].")


class ClipImageSimilarityResource(
    BaseResource[ClipImageSimilarityInput, ClipImageSimilarityOutput]
):
    """Image–image semantic similarity using CLIP ViT-B/32.

    Encodes both images into the CLIP embedding space and returns their
    cosine similarity (0 = unrelated, 1 = identical).
    """

    task_spec = ImageSimilarity.clip

    def __init__(
        self,
        name: str = "openai/clip-vit-base-patch32",
        resource_manager: Any = None,
    ) -> None:
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[ClipImageSimilarityInput]:
        return ClipImageSimilarityInput

    @property
    def output_schema(self) -> Type[ClipImageSimilarityOutput]:
        return ClipImageSimilarityOutput

    @property
    def base_description(self) -> str:
        return (
            "Image-image semantic similarity using CLIP ViT-B/32. "
            "Returns cosine similarity (0–1) between two image embeddings. "
            "Useful for near-duplicate detection, visual search, and ranking."
        )

    def _load_model(self) -> Any:
        from transformers import CLIPModel, CLIPProcessor  # type: ignore[import-untyped]

        logger.info(f"[{self.name}] Loading CLIP model for image similarity...")
        processor = CLIPProcessor.from_pretrained(self.name)
        model = CLIPModel.from_pretrained(self.name)
        if self.device >= 0:
            import torch
            model = model.to(torch.device(f"cuda:{self.device}"))
        return processor, model

    @staticmethod
    def _load_image(img: Any):
        from PIL import Image as PILImage
        import requests, io

        if isinstance(img, PILImage.Image):
            return img
        if isinstance(img, str) and (img.startswith("http://") or img.startswith("https://")):
            resp = requests.get(img, timeout=30)
            resp.raise_for_status()
            return PILImage.open(io.BytesIO(resp.content)).convert("RGB")
        return PILImage.open(img).convert("RGB")

    def _encode(self, images: list) -> "np.ndarray":
        import torch

        processor, model = self._model
        pil_imgs = [self._load_image(img) for img in images]
        inputs = processor(images=pil_imgs, return_tensors="pt", padding=True)
        if self.device >= 0:
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            feats = model.get_image_features(**inputs)
        feats = feats.cpu().numpy().astype(np.float32)
        norms = np.linalg.norm(feats, axis=1, keepdims=True)
        return feats / np.maximum(norms, 1e-8)

    def _predict_batch_impl(
        self, inputs: List[ClipImageSimilarityInput]
    ) -> List[ClipImageSimilarityOutput]:
        imgs1 = [inp.image1 for inp in inputs]
        imgs2 = [inp.image2 for inp in inputs]
        embs1 = self._encode(imgs1)
        embs2 = self._encode(imgs2)
        cosines = (embs1 * embs2).sum(axis=1)
        scores = np.clip((cosines + 1.0) / 2.0, 0.0, 1.0)
        return [ClipImageSimilarityOutput(score=float(s)) for s in scores]
