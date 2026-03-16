import torch
from typing import List, Type, Any
from pydantic import Field
import requests
from PIL import Image, ImageOps
from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import ImageEditing

# Lazy import for diffusers to avoid overhead if not used
try:
    from diffusers import StableDiffusionInstructPix2PixPipeline, EulerAncestralDiscreteScheduler
except ImportError:
    StableDiffusionInstructPix2PixPipeline = None
    EulerAncestralDiscreteScheduler = None

import logging
logger = logging.getLogger(__name__)

# --- Schemas ---

class InstructPix2PixInput(DictCompatibleModel):
    image: Any = Field(
        ..., 
        description="Original input image (PIL.Image object) to be edited."
    )
    instruction: str = Field(
        ..., 
        description="Text instruction for editing (e.g., 'turn him into cyborg', 'make it look like a painting')."
    )

class InstructPix2PixOutput(DictCompatibleModel):
    edited_image: Any = Field(
        ..., 
        description="The resulting edited image (PIL.Image object)."
    )

# --- Resource Implementation ---

class InstructPix2PixResource(BaseResource[InstructPix2PixInput, InstructPix2PixOutput]):
    task_spec = ImageEditing.default

    def __init__(self, name="timbrooks/instruct-pix2pix", resource_manager=None):
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[InstructPix2PixInput]:
        return InstructPix2PixInput

    @property
    def output_schema(self) -> Type[InstructPix2PixOutput]:
        return InstructPix2PixOutput

    @property
    def base_description(self) -> str:
        return (
            "Image editing model based on Stable Diffusion (InstructPix2Pix). "
            "Takes an image and a text instruction to generate a modified version of the image "
            "that follows the instruction."
        )

    def _load_model(self) -> Any:
        if StableDiffusionInstructPix2PixPipeline is None:
            raise ImportError("Please install 'diffusers', 'accelerate', and 'transformers' to use InstructPix2Pix.")

        logger.info(f"[{self.name}] Loading InstructPix2Pix pipeline on device {self.device}...")
        
        # Determine dtype based on device (fp16 is recommended for GPUs)
        torch_dtype = torch.float16 if "cuda" in str(self.device) else torch.float32
        
        pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
            self.name,
            torch_dtype=torch_dtype,
            safety_checker=None  # As per your example snippet
        )
        
        # Scheduler setup as per recommended usage
        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
        
        # Move to device
        pipe.to(self.device)
        
        return pipe

    def _predict_batch_impl(self, inputs: List[InstructPix2PixInput]) -> List[InstructPix2PixOutput]:
        prompts = [i.instruction for i in inputs]
        
        images = []
        for inp in inputs:
            img_data = inp.image
            
            if isinstance(img_data, str):
                try:
                    if img_data.startswith("http"):
                        img_data = Image.open(requests.get(img_data, stream=True).raw)
                    else:
                        img_data = Image.open(img_data)
                    img_data = ImageOps.exif_transpose(img_data)
                    img_data = img_data.convert("RGB")
                except Exception as e:
                    logger.error(f"Failed to load image from {inp.image}: {e}")
                    raise e
            
            images.append(img_data)
        
        # Inference
        results = self._model(
            prompt=prompts,
            image=images,
            num_inference_steps=20,
            image_guidance_scale=1.5
        ).images

        outputs = []
        for img in results:
            outputs.append(InstructPix2PixOutput(edited_image=img))
            
        return outputs