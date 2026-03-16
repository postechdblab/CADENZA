"""TrOCR handwritten text recognition resource.

Recognises handwritten text in images using Microsoft's TrOCR model
fine-tuned on the IAM Handwriting Database. Complements trocr_base_printed
which handles printed/typed text.
"""
import logging
from typing import Any, List, Type

from pydantic import Field
from transformers import TrOCRProcessor, VisionEncoderDecoderModel  # type: ignore[import-untyped]

from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import OCR

logger = logging.getLogger(__name__)


class TrOcrHandwrittenInput(DictCompatibleModel):
    image: Any = Field(
        ...,
        description=(
            "Image containing handwritten text. "
            "Accepts a URL, file path, or PIL Image. "
            "Best results on cropped single-line handwriting."
        ),
    )


class TrOcrHandwrittenOutput(DictCompatibleModel):
    text: str = Field(
        ...,
        description="The recognised handwritten text string extracted from the image.",
    )


class TrOcrHandwrittenResource(BaseResource[TrOcrHandwrittenInput, TrOcrHandwrittenOutput]):
    """Handwritten text recognition using TrOCR (Transformer OCR).

    Fine-tuned on the IAM Handwriting Database. Extracts handwritten text
    from images such as scanned forms, notes, and historical documents.
    For printed/typed text use TrOcrResource (trocr_base_printed).
    """

    task_spec = OCR.Handwritten.default

    def __init__(
        self,
        name: str = "microsoft/trocr-base-handwritten",
        resource_manager: Any = None,
    ) -> None:
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[TrOcrHandwrittenInput]:
        return TrOcrHandwrittenInput

    @property
    def output_schema(self) -> Type[TrOcrHandwrittenOutput]:
        return TrOcrHandwrittenOutput

    @property
    def base_description(self) -> str:
        return (
            "Handwritten text recognition (OCR) using TrOCR fine-tuned on the IAM Handwriting Database. "
            "Extracts handwritten text from scanned documents, forms, notes, and historical manuscripts. "
            "For printed or typed text, use the TrOcrResource instead."
        )

    def _load_model(self) -> Any:
        logger.info(
            f"[{self.name}] Loading TrOCR handwritten model & processor on device {self.device}..."
        )
        processor = TrOCRProcessor.from_pretrained(self.name)
        model = VisionEncoderDecoderModel.from_pretrained(self.name)

        if self.device >= 0:
            model = model.to(f"cuda:{self.device}")

        return {"model": model, "processor": processor}

    def _predict_batch_impl(
        self, inputs: List[TrOcrHandwrittenInput]
    ) -> List[TrOcrHandwrittenOutput]:
        model = self._model["model"]
        processor = self._model["processor"]
        device = f"cuda:{self.device}" if self.device >= 0 else "cpu"

        images = [self._load_image(inp.image) for inp in inputs]

        pixel_values = processor(images=images, return_tensors="pt").pixel_values.to(device)
        generated_ids = model.generate(pixel_values)
        generated_texts = processor.batch_decode(generated_ids, skip_special_tokens=True)

        return [TrOcrHandwrittenOutput(text=text) for text in generated_texts]
