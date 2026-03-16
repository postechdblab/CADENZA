from typing import List, Type, Any, Dict
from pydantic import Field
from transformers import pipeline
import numpy as np
from PIL import Image

from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import ImageSegmentation
import logging

logger = logging.getLogger(__name__)

# --- Data Schema ---

class SamRegion(DictCompatibleModel):
    mask: Any = Field(..., description="Binary mask (Boolean array or PIL Image).")
    bbox: List[float] = Field(..., description="Bounding box [x, y, w, h] or [x1, y1, x2, y2].")
    score: float = Field(..., description="IoU (Intersection over Union) predicted score.")

class SamInput(DictCompatibleModel):
    image: Any = Field(
        ..., 
        description="Input image (PIL.Image object or URL string) to segment."
    )

class SamOutput(DictCompatibleModel):
    regions: List[SamRegion] = Field(
        ..., 
        description="List of segmented regions detected in the image."
    )

# --- Resource Implementation ---

class SamVitBaseResource(BaseResource[SamInput, SamOutput]):
    task_spec = ImageSegmentation.default

    def __init__(self, name="facebook/sam-vit-base", resource_manager=None):
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[SamInput]:
        return SamInput

    @property
    def output_schema(self) -> Type[SamOutput]:
        return SamOutput

    @property
    def base_description(self) -> str:
        return (
            "Segment Anything Model (SAM) - ViT Base version. "
            "Performs automatic zero-shot mask generation for all objects in an image. "
            "Returns segmentation masks, bounding boxes, and IoU scores."
        )

    def _load_model(self) -> Any:
        logger.info(f"[{self.name}] Loading SAM 'mask-generation' pipeline on {self.device}...")
        
        # points_per_batch defaults to 64, explicit setting helps OOM prevention on smaller GPUs
        return pipeline(
            "mask-generation",
            model=self.name,
            device=self.device,
            points_per_batch=64 
        )

    def _predict_batch_impl(self, inputs: List[SamInput]) -> List[SamOutput]:
        images = [i.image for i in inputs]
        
        # SAM pipeline in transformers returns a Dict per image
        # Output format usually: {'masks': [...], 'scores': [...], 'boxes': [...]} 
        # or a list of dicts depending on version. We handle the Dict structure from docs.
        results = self._model(images)

        outputs = []
        for res in results:
            # res is expected to be a dict with keys: 'masks', 'scores', 'boxes' (or similar)
            # HuggingFace pipeline output normalization
            
            regions = []
            
            # Extract arrays. The pipeline returns tensors or numpy arrays.
            # We assume 'masks' is [N, H, W], 'scores' is [N], 'boxes' is [N, 4]
            masks = res.get("masks")
            scores = res.get("scores") 
            boxes = res.get("boxes") # Usually [x1, y1, x2, y2]
            
            if masks is not None:
                # Iterate over detected masks
                num_masks = len(masks)
                for i in range(num_masks):
                    regions.append(SamRegion(
                        mask=masks[i],  # Keep raw boolean mask or convert to PIL if needed
                        bbox=boxes[i].tolist() if boxes is not None else [],
                        score=float(scores[i]) if scores is not None else 0.0
                    ))
            
            outputs.append(SamOutput(regions=regions))
            
        return outputs