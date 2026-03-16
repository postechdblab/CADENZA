"""Mask2Former semantic segmentation resource.

Mask2Former unifies semantic, instance, and panoptic segmentation in a single
architecture.  Unlike SAM (which requires point/box prompts), Mask2Former
produces dense per-pixel class predictions for the whole image automatically.

Used for OpImageRegion semantic coverage — complements grounding_dino_base (which
requires text prompts) and sam_resource (which requires spatial prompts).

Model: facebook/mask2former-swin-large-ade-semantic
Trained on ADE20K (150 semantic classes: room, furniture, nature, sky, …).
"""
import logging
from typing import Any, List, Type

from pydantic import Field

from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import ImageSegmentation

logger = logging.getLogger(__name__)


class Mask2FormerInput(DictCompatibleModel):
    image: Any = Field(
        ...,
        description="Image to segment. Accepts URL string, file path, or PIL Image.",
    )


class SegmentRegion(DictCompatibleModel):
    label: str = Field(..., description="Semantic class label (e.g., 'wall', 'sky', 'person').")
    label_id: int = Field(..., description="Integer class ID in the ADE20K label set.")
    pixel_ratio: float = Field(
        ...,
        description="Fraction of image pixels belonging to this segment (0.0–1.0).",
    )


class Mask2FormerOutput(DictCompatibleModel):
    segments: List[SegmentRegion] = Field(
        default_factory=list,
        description=(
            "Detected semantic regions sorted by pixel_ratio (largest first). "
            "Each entry describes one semantic class present in the image."
        ),
    )
    num_classes: int = Field(
        ...,
        description="Total number of distinct semantic classes detected in the image.",
    )


class Mask2FormerSegmentationResource(BaseResource[Mask2FormerInput, Mask2FormerOutput]):
    """Semantic segmentation using Mask2Former (Swin-Large, ADE20K).

    Produces dense per-pixel semantic labels without requiring any prompts.
    Returns the set of semantic regions present in the image along with their
    relative coverage (pixel_ratio).  Suitable for scene understanding,
    region detection, and content-aware processing.
    """

    task_spec = ImageSegmentation.semantic

    def __init__(
        self,
        name: str = "facebook/mask2former-swin-large-ade-semantic",
        resource_manager: Any = None,
    ) -> None:
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[Mask2FormerInput]:
        return Mask2FormerInput

    @property
    def output_schema(self) -> Type[Mask2FormerOutput]:
        return Mask2FormerOutput

    @property
    def base_description(self) -> str:
        return (
            "Mask2Former semantic segmentation on ADE20K (150 classes). "
            "Automatically detects and labels every semantic region in an image "
            "(e.g., wall, floor, sky, person, car) without requiring any prompts. "
            "Returns detected classes with their pixel coverage ratios."
        )

    def _load_model(self) -> Any:
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

        logger.info(f"[{self.name}] Loading Mask2Former processor & model on device {self.device}...")
        processor = AutoImageProcessor.from_pretrained(self.name)
        model = Mask2FormerForUniversalSegmentation.from_pretrained(self.name)
        if self.device >= 0:
            model = model.to(f"cuda:{self.device}")
        return {"model": model, "processor": processor}

    def _predict_batch_impl(self, inputs: List[Mask2FormerInput]) -> List[Mask2FormerOutput]:
        import torch

        model = self._model["model"]
        processor = self._model["processor"]
        device = f"cuda:{self.device}" if self.device >= 0 else "cpu"

        outputs: List[Mask2FormerOutput] = []

        for inp in inputs:
            image = self._load_image(inp.image)
            width, height = image.size
            total_pixels = width * height

            model_inputs = processor(images=image, return_tensors="pt").to(device)

            with torch.no_grad():
                model_outputs = model(**model_inputs)

            # Post-process to get semantic segmentation map (H x W tensor of class ids)
            seg_maps = processor.post_process_semantic_segmentation(
                model_outputs,
                target_sizes=[(height, width)],
            )
            seg_map = seg_maps[0]  # shape: (H, W), dtype=long, on CPU after post-process

            id2label = model.config.id2label

            # Count pixels per class
            unique_ids = seg_map.unique().tolist()
            segments: List[SegmentRegion] = []
            for cls_id in unique_ids:
                count = int((seg_map == cls_id).sum().item())
                label = id2label.get(cls_id, f"class_{cls_id}")
                segments.append(
                    SegmentRegion(
                        label=label,
                        label_id=int(cls_id),
                        pixel_ratio=round(count / total_pixels, 4),
                    )
                )

            segments.sort(key=lambda s: s.pixel_ratio, reverse=True)
            outputs.append(
                Mask2FormerOutput(segments=segments, num_classes=len(segments))
            )

        return outputs
