"""Image classification resource.

Uses Vision Transformer (ViT) fine-tuned on ImageNet-21k/ImageNet-2012
to classify images into 1,000 categories. get_variants() provides larger
and higher-resolution variants.
"""
import logging
from typing import Any, Dict, List, Type

from pydantic import Field

from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import ImageClassification

logger = logging.getLogger(__name__)


class ImageClassificationInput(DictCompatibleModel):
    image: Any = Field(
        ...,
        description="Image to classify. Accepts a URL, file path, or PIL Image object.",
    )
    top_k: int = Field(
        5,
        description="Number of top predicted classes to return. Default is 5.",
    )


class LabelScore(DictCompatibleModel):
    label: str = Field(..., description="Predicted class label.")
    score: float = Field(..., description="Confidence score (0.0–1.0) for this class.")


class ImageClassificationOutput(DictCompatibleModel):
    predictions: List[LabelScore] = Field(
        ...,
        description="Top-k predicted classes sorted by confidence score (highest first).",
    )
    top_label: str = Field(
        ...,
        description="The single most likely class label.",
    )
    top_score: float = Field(
        ...,
        description="Confidence score for the top predicted class.",
    )


class ImageClassificationResource(BaseResource[ImageClassificationInput, ImageClassificationOutput]):
    """Image classification using Vision Transformer (ViT) pre-trained on ImageNet.

    Classifies images into one of 1,000 ImageNet categories. Use get_variants()
    to access larger or higher-resolution variants for improved accuracy.
    """

    def __init__(
        self,
        name: str = "google/vit-base-patch16-224",
        resource_manager: Any = None,
    ) -> None:
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[ImageClassificationInput]:
        return ImageClassificationInput

    @property
    def output_schema(self) -> Type[ImageClassificationOutput]:
        return ImageClassificationOutput

    @property
    def base_description(self) -> str:
        return (
            "Image classification tool using Vision Transformer (ViT) pre-trained on ImageNet. "
            "Classifies images into 1,000 categories with state-of-the-art accuracy. "
            "Returns top-k predictions with confidence scores."
        )

    @classmethod
    def get_variants(cls) -> Dict["ImageClassification", "ImageClassificationResource"]:
        return {
            ImageClassification.base_16:  cls(name="google/vit-base-patch16-224"),
            ImageClassification.base_32:  cls(name="google/vit-base-patch32-224-in21k"),
            ImageClassification.large_16: cls(name="google/vit-large-patch16-224"),
            ImageClassification.base_384: cls(name="google/vit-base-patch16-384"),
        }

    def _load_model(self) -> Any:
        from transformers import pipeline  # type: ignore[import-untyped]

        logger.info(
            f"[{self.name}] Loading image classification pipeline on device {self.device}..."
        )
        return pipeline(
            "image-classification",
            model=self.name,
            device=self.device,
        )

    def _predict_batch_impl(
        self, inputs: List[ImageClassificationInput]
    ) -> List[ImageClassificationOutput]:
        outputs: List[ImageClassificationOutput] = []

        for inp in inputs:
            image = self._load_image(inp.image)
            results = self._model(image, top_k=inp.top_k)

            predictions = [
                LabelScore(label=r["label"], score=float(r["score"]))
                for r in results
            ]
            # Results are already sorted by score descending
            top = predictions[0] if predictions else LabelScore(label="", score=0.0)
            outputs.append(
                ImageClassificationOutput(
                    predictions=predictions,
                    top_label=top.label,
                    top_score=top.score,
                )
            )

        return outputs
