from pathlib import Path
from typing import List, Optional, Type, Any, Union
from pydantic import Field
import requests
from PIL import Image
from ultralytics import YOLO
from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import ObjectDetection

import logging
logger = logging.getLogger(__name__)

_COCO_KPT_LABELS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

# Local .pt weights are stored in models/ at the repo root.
# Ultralytics will auto-download if the file is not found locally.
_MODELS_DIR = Path(__file__).parents[4] / "models"

class YoloInput(DictCompatibleModel):
    image: Any = Field(..., description="Image to analyze. Accepts URL string, file path, or PIL Image.")

class BoundingBox(DictCompatibleModel):
    x1: float = Field(..., description="Left coordinate.")
    y1: float = Field(..., description="Top coordinate.")
    x2: float = Field(..., description="Right coordinate.")
    y2: float = Field(..., description="Bottom coordinate.")

class DetectedObject(DictCompatibleModel):
    label: str = Field(..., description="Class name of the detected object (e.g., 'person', 'car').")
    score: float = Field(..., description="Confidence score (0.0 - 1.0).")
    box: BoundingBox = Field(..., description="Coordinates of the bounding box.")

class YoloOutput(DictCompatibleModel):
    objects: List[DetectedObject] = Field(..., description="List of detected objects in the image.")
    keypoints: Optional[List[List[dict]]] = Field(
        None,
        description=(
            "Per-person keypoints from pose model. Each element is one person's keypoints: "
            "a list of {kpt_idx, label, x, y, score} dicts with (x, y) normalised to [0, 1]."
        ),
    )

class YoloV8Resource(BaseResource[YoloInput, YoloOutput]):
    def __init__(self, name="yolov8n.pt", resource_manager=None):
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[YoloInput]:
        return YoloInput

    @property
    def output_schema(self) -> Type[YoloOutput]:
        return YoloOutput

    @property
    def base_description(self) -> str:
        return (
            "YOLOv8 Object Detection model. "
            "Identifies and locates objects in an image, returning their class labels, "
            "confidence scores, and bounding box coordinates."
        )

    @classmethod
    def get_variants(cls):
        return {
            ObjectDetection.General.nano:        cls(name="yolov8n.pt"),
            ObjectDetection.General.small:       cls(name="yolov8s.pt"),
            ObjectDetection.General.medium:      cls(name="yolov8m.pt"),
            ObjectDetection.General.large:       cls(name="yolov8l.pt"),
            ObjectDetection.General.xlarge:      cls(name="yolov8x.pt"),
            ObjectDetection.General.v11_nano:    cls(name="yolo11n.pt"),
            ObjectDetection.General.v11_small:   cls(name="yolo11s.pt"),
            ObjectDetection.General.v11_medium:  cls(name="yolo11m.pt"),
            ObjectDetection.Pose.nano:   cls(name="yolov8n-pose.pt"),
            ObjectDetection.Pose.medium: cls(name="yolov8m-pose.pt"),
        }

    def _load_model(self) -> Any:
        logger.info(f"[{self.name}] Loading YOLOv8 model...")
        local_path = _MODELS_DIR / self.name
        model_path = str(local_path) if local_path.exists() else self.name
        return YOLO(model_path)

    def _predict_batch_impl(self, inputs: List[YoloInput]) -> List[YoloOutput]:
        images = [self._load_image(inp.image) for inp in inputs]
        
        device = self.device if self.device >= 0 else "cpu"
        
        results = self._model(
            images, 
            device=device, 
            verbose=False
        )

        outputs = []
        for res in results:
            detected_objects = []

            for box in res.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                label = res.names[cls_id]
                detected_objects.append(DetectedObject(
                    label=label,
                    score=conf,
                    box=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                ))

            # Extract per-person keypoints if this is a pose model result
            person_keypoints = None
            if res.keypoints is not None:
                h, w = res.orig_shape
                kpt_xy = res.keypoints.xy.cpu().numpy()   # [n_persons, n_kpts, 2]
                kpt_conf = (
                    res.keypoints.conf.cpu().numpy()
                    if res.keypoints.conf is not None
                    else None
                )
                person_keypoints = []
                for p_idx in range(len(kpt_xy)):
                    pkpts = []
                    for k_idx, (px, py) in enumerate(kpt_xy[p_idx]):
                        kconf = float(kpt_conf[p_idx][k_idx]) if kpt_conf is not None else 0.5
                        label = (
                            _COCO_KPT_LABELS[k_idx]
                            if k_idx < len(_COCO_KPT_LABELS)
                            else str(k_idx)
                        )
                        pkpts.append({
                            "kpt_idx": k_idx,
                            "label": label,
                            "x": float(px) / w if w > 0 else 0.0,
                            "y": float(py) / h if h > 0 else 0.0,
                            "score": kconf,
                        })
                    person_keypoints.append(pkpts)

            outputs.append(YoloOutput(objects=detected_objects, keypoints=person_keypoints))

        return outputs