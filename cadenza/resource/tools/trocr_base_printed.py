from typing import List, Type, Any
from pydantic import Field
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import OCR

import logging
logger = logging.getLogger(__name__)

class TrOcrInput(DictCompatibleModel):
    image: Any = Field(..., description="Image containing text to recognize. Accepts URL, file path, or PIL Image.")

class TrOcrOutput(DictCompatibleModel):
    text: str = Field(..., description="The recognized text string extracted from the image.")

class TrOcrResource(BaseResource[TrOcrInput, TrOcrOutput]):
    def __init__(self, name="microsoft/trocr-base-printed", resource_manager=None):
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[TrOcrInput]:
        return TrOcrInput

    @property
    def output_schema(self) -> Type[TrOcrOutput]:
        return TrOcrOutput

    @property
    def base_description(self) -> str:
        return (
            "TrOCR (Transformer-based Optical Character Recognition) model. "
            "Extracts printed text from images. "
            "Best suited for cropped images containing single lines of text or clear printed documents."
        )

    @classmethod
    def get_variants(cls):
        return {
            OCR.Printed.base:  cls(name="microsoft/trocr-base-printed"),
            OCR.Printed.small: cls(name="microsoft/trocr-small-printed"),
        }

    def _load_model(self) -> Any:
        logger.info(f"[{self.name}] Loading TrOCR model & processor on device {self.device}...")
        processor = TrOCRProcessor.from_pretrained(self.name)
        model = VisionEncoderDecoderModel.from_pretrained(self.name)
        
        if self.device >= 0:
            model = model.to(f"cuda:{self.device}")
            
        return {"model": model, "processor": processor}

    def _predict_batch_impl(self, inputs: List[TrOcrInput]) -> List[TrOcrOutput]:
        model = self._model["model"]
        processor = self._model["processor"]
        device = f"cuda:{self.device}" if self.device >= 0 else "cpu"

        # 1. Load Images
        images = [self._load_image(inp.image) for inp in inputs]
        
        # 2. Preprocess
        # TrOCR expects 'pixel_values'
        pixel_values = processor(images=images, return_tensors="pt").pixel_values.to(device)

        # 3. Generate (Inference)
        generated_ids = model.generate(pixel_values)
        
        # 4. Decode
        generated_texts = processor.batch_decode(generated_ids, skip_special_tokens=True)

        # 5. Output Construction
        return [TrOcrOutput(text=text) for text in generated_texts]