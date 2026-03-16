from typing import List, Type, Any
from pydantic import Field
import torch
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import ZeroShotObjectDetection

import logging
logger = logging.getLogger(__name__)

class GroundingDinoInput(DictCompatibleModel):
    image: Any = Field(..., description="Image to analyze. Accepts URL, file path, or PIL Image.")
    candidate_labels: List[str] = Field(..., description="List of object names to detect (e.g. ['cat', 'remote control']).")
    box_threshold: float = Field(0.35, description="Threshold for bounding box confidence.")
    text_threshold: float = Field(0.25, description="Threshold for text association confidence.")

class BoundingBox(DictCompatibleModel):
    xmin: int = Field(..., description="Left coordinate.")
    ymin: int = Field(..., description="Top coordinate.")
    xmax: int = Field(..., description="Right coordinate.")
    ymax: int = Field(..., description="Bottom coordinate.")

class GroundingDinoObject(DictCompatibleModel):
    label: str = Field(..., description="The detected object label.")
    score: float = Field(..., description="Confidence score.")
    box: BoundingBox = Field(..., description="Bounding box coordinates.")

class GroundingDinoOutput(DictCompatibleModel):
    objects: List[GroundingDinoObject] = Field(..., description="List of detected objects.")

class GroundingDinoResource(BaseResource[GroundingDinoInput, GroundingDinoOutput]):
    task_spec = ZeroShotObjectDetection.default

    def __init__(self, name="IDEA-Research/grounding-dino-base", resource_manager=None):
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[GroundingDinoInput]:
        return GroundingDinoInput

    @property
    def output_schema(self) -> Type[GroundingDinoOutput]:
        return GroundingDinoOutput

    @property
    def base_description(self) -> str:
        return (
            "Grounding DINO for Zero-Shot Object Detection. "
            "Detects arbitrary objects specified by text labels without pre-training on those specific classes. "
            "Combines DINO-based object detection with grounded pre-training."
        )

    def _load_model(self) -> Any:
        logger.info(f"[{self.name}] Loading Grounding DINO model & processor on device {self.device}...")
        processor = AutoProcessor.from_pretrained(self.name)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(self.name)
        
        if self.device >= 0:
            model = model.to(f"cuda:{self.device}")
            
        return {"model": model, "processor": processor}

    def _predict_batch_impl(self, inputs: List[GroundingDinoInput]) -> List[GroundingDinoOutput]:
        model = self._model["model"]
        processor = self._model["processor"]
        device = f"cuda:{self.device}" if self.device >= 0 else "cpu"
        
        outputs = []

        for item in inputs:
            # 1. Prepare Image
            image = self._load_image(item.image)
            
            # 2. Prepare Text Query
            # Model requirement: lowercased + end with a dot. 
            # We join multiple labels into one string "cat. dog." for the processor.
            labels = [l.lower().strip().rstrip(".") for l in item.candidate_labels]
            text_prompt = ". ".join(labels) + "."
            
            # 3. Process Inputs
            proc_inputs = processor(
                images=image, 
                text=text_prompt, 
                return_tensors="pt"
            ).to(device)

            # 4. Inference
            with torch.no_grad():
                model_outputs = model(**proc_inputs)

            # 5. Post-process
            target_sizes = [image.size[::-1]] # (height, width)
            results = processor.post_process_grounded_object_detection(
                model_outputs,
                proc_inputs.input_ids,
                threshold=item.box_threshold,
                text_threshold=item.text_threshold,
                target_sizes=target_sizes
            )[0] # We process one image at a time in this loop

            # 6. Format Output
            detected_objects = []
            for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
                # box is [x_min, y_min, x_max, y_max]
                box_vals = box.cpu().numpy().astype(int)
                detected_objects.append(GroundingDinoObject(
                    label=label,
                    score=float(score),
                    box=BoundingBox(
                        xmin=box_vals[0], 
                        ymin=box_vals[1], 
                        xmax=box_vals[2], 
                        ymax=box_vals[3]
                    )
                ))
            
            outputs.append(GroundingDinoOutput(objects=detected_objects))

        return outputs