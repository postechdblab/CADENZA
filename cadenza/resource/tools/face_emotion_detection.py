"""Face emotion detection resource (vision-based).

ViT fine-tuned on FER2013 for classifying facial expressions.
Unlike text-based emotion models, this resource works directly on images
of faces — useful for video analysis, photo moderation, and affective UX.

Detects 7 expressions: angry, disgust, fear, happy, neutral, sad, surprise.

Model: trpakov/vit-face-expression
"""
import logging
from typing import Any, List, Type

from pydantic import Field

from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import FaceEmotion

logger = logging.getLogger(__name__)

_EXPRESSIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]


class FaceEmotionInput(DictCompatibleModel):
    image: Any = Field(
        ...,
        description=(
            "Image containing a face. Accepts URL string, file path, or PIL Image. "
            "Works best when the face is clearly visible and reasonably centred."
        ),
    )


class ExpressionScore(DictCompatibleModel):
    expression: str = Field(..., description="Facial expression label.")
    score: float = Field(..., description="Confidence score (0.0–1.0).")


class FaceEmotionOutput(DictCompatibleModel):
    emotion: str = Field(..., description="Top-1 predicted facial expression.")
    score: float = Field(..., description="Top-1 confidence score.")
    all_scores: List[ExpressionScore] = Field(
        ...,
        description="Scores for all expression classes, sorted by score descending.",
    )


class FaceEmotionDetectionResource(BaseResource[FaceEmotionInput, FaceEmotionOutput]):
    """Facial expression classification using ViT (FER2013, 7 expressions).

    Classifies facial emotions from images: angry, disgust, fear, happy,
    neutral, sad, surprise.  Complements audio and text emotion models for
    multi-modal affective analysis.
    """

    task_spec = FaceEmotion.default

    def __init__(
        self,
        name: str = "trpakov/vit-face-expression",
        resource_manager: Any = None,
    ) -> None:
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[FaceEmotionInput]:
        return FaceEmotionInput

    @property
    def output_schema(self) -> Type[FaceEmotionOutput]:
        return FaceEmotionOutput

    @property
    def base_description(self) -> str:
        return (
            "Vision Transformer (ViT) facial expression classification (FER2013, 7 classes). "
            "Detects: angry, disgust, fear, happy, neutral, sad, surprise from face images. "
            "Complements text and audio emotion models for multi-modal affective analysis."
        )

    def _load_model(self) -> Any:
        from transformers import pipeline

        device = self.device if self.device >= 0 else -1
        logger.info(f"[{self.name}] Loading face emotion pipeline on device {device}...")
        return pipeline(
            "image-classification",
            model=self.name,
            device=device,
        )

    def _predict_batch_impl(
        self, inputs: List[FaceEmotionInput]
    ) -> List[FaceEmotionOutput]:
        outputs: List[FaceEmotionOutput] = []

        for inp in inputs:
            image = self._load_image(inp.image)
            results = self._model(image, top_k=len(_EXPRESSIONS))

            # Normalise to list
            if isinstance(results, dict):
                results = [results]

            all_scores = [
                ExpressionScore(expression=r["label"].lower(), score=float(r["score"]))
                for r in results
            ]
            all_scores.sort(key=lambda x: x.score, reverse=True)

            outputs.append(
                FaceEmotionOutput(
                    emotion=all_scores[0].expression,
                    score=all_scores[0].score,
                    all_scores=all_scores,
                )
            )

        return outputs
