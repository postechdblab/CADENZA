"""YOLO-World zero-shot open-vocabulary object detection resource.

YOLO-World extends YOLOv8 with text-conditioned detection: you provide a list
of class names at inference time and the model detects those objects without
any fine-tuning.  This covers OpImageObj for open-vocabulary / zero-shot scenarios.

Model: ultralytics/YOLO-World (YOLOv8-based, uses same ultralytics API)
"""
import logging
from typing import Any, List, Type

from pydantic import Field
from ultralytics import YOLO

from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import ZeroShotObjectDetection

logger = logging.getLogger(__name__)


class YoloWorldInput(DictCompatibleModel):
    image: Any = Field(
        ...,
        description="Image to analyse. Accepts URL string, file path, or PIL Image.",
    )
    candidate_labels: List[str] = Field(
        ...,
        description=(
            "List of object class names to detect (e.g., ['person', 'red car', 'bicycle']). "
            "YOLO-World uses these as open-vocabulary prompts — no pre-training required."
        ),
    )
    confidence_threshold: float = Field(
        0.3,
        description="Minimum confidence score (0.0–1.0) for a detection to be returned.",
    )


class BoundingBox(DictCompatibleModel):
    x1: float = Field(..., description="Left coordinate.")
    y1: float = Field(..., description="Top coordinate.")
    x2: float = Field(..., description="Right coordinate.")
    y2: float = Field(..., description="Bottom coordinate.")


class DetectedObject(DictCompatibleModel):
    label: str = Field(..., description="Detected class name from candidate_labels.")
    score: float = Field(..., description="Confidence score (0.0–1.0).")
    box: BoundingBox = Field(..., description="Bounding box coordinates.")


class YoloWorldOutput(DictCompatibleModel):
    objects: List[DetectedObject] = Field(
        default_factory=list,
        description="List of detected objects matching the candidate labels.",
    )


class YoloWorldResource(BaseResource[YoloWorldInput, YoloWorldOutput]):
    """Zero-shot open-vocabulary object detection using YOLO-World.

    Unlike standard YOLO, YOLO-World accepts arbitrary text class names at
    inference time — no re-training needed.  Ideal for ad-hoc detection queries
    such as 'find all blue trucks' or 'locate fire extinguishers'.
    """

    task_spec = ZeroShotObjectDetection.world

    def __init__(
        self,
        name: str = "yolov8x-worldv2.pt",
        resource_manager: Any = None,
    ) -> None:
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[YoloWorldInput]:
        return YoloWorldInput

    @property
    def output_schema(self) -> Type[YoloWorldOutput]:
        return YoloWorldOutput

    @property
    def base_description(self) -> str:
        return (
            "YOLO-World zero-shot object detection. "
            "Detects arbitrary objects described by free-text class names, "
            "without requiring model fine-tuning. Supports open-vocabulary queries "
            "such as 'person wearing a helmet' or 'damaged package'."
        )

    @classmethod
    def get_variants(cls):
        return {
            ZeroShotObjectDetection.world: cls(name="yolov8x-worldv2.pt"),
        }

    def _load_model(self) -> Any:
        logger.info(f"[{self.name}] Loading YOLO-World model...")
        return YOLO(self.name)

    def _predict_batch_impl(self, inputs: List[YoloWorldInput]) -> List[YoloWorldOutput]:
        device = self.device if self.device >= 0 else "cpu"

        outputs: List[YoloWorldOutput] = []

        # YOLO-World requires setting classes before inference; since candidate_labels
        # may differ per item, process each item individually.
        for inp in inputs:
            image = self._load_image(inp.image)
            labels = inp.candidate_labels

            # Set open-vocabulary classes for this inference call
            self._model.set_classes(labels)

            results = self._model(
                image,
                device=device,
                verbose=False,
                conf=inp.confidence_threshold,
            )

            detected_objects: List[DetectedObject] = []
            for res in results:
                for box in res.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    conf = float(box.conf[0])
                    cls_id = int(box.cls[0])
                    label = res.names[cls_id]
                    detected_objects.append(
                        DetectedObject(
                            label=label,
                            score=conf,
                            box=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                        )
                    )

            outputs.append(YoloWorldOutput(objects=detected_objects))

        return outputs
