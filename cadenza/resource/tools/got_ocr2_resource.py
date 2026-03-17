"""GOT-OCR2 unified document OCR resource.

GOT-OCR2 (General OCR Theory 2.0) is a 580M-parameter end-to-end OCR model
that handles all document types in a single model:
- Plain text (printed and scene text)
- Formatted documents (tables, multi-column layouts)
- Mathematical formulas (LaTeX output)
- Charts and figures

This replaces the need for separate TrOCR-printed and TrOCR-handwritten models
and adds structured-document understanding.

Model: stepfun-ai/GOT-OCR-2.0-hf
"""
import logging
from typing import Any, List, Literal, Type

from pydantic import Field

from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import OCR

logger = logging.getLogger(__name__)

OcrType = Literal["ocr", "format"]


class GotOcr2Input(DictCompatibleModel):
    image: Any = Field(
        ...,
        description="Document image to process. Accepts URL string, file path, or PIL Image.",
    )
    ocr_type: OcrType = Field(
        "ocr",
        description=(
            "OCR mode: "
            "'ocr' = plain text extraction (default); "
            "'format' = structure-preserving output (tables → markdown, formulas → LaTeX)."
        ),
    )


class GotOcr2Output(DictCompatibleModel):
    text: str = Field(
        ...,
        description=(
            "Extracted text. In 'ocr' mode this is plain text; "
            "in 'format' mode it may include Markdown tables or LaTeX math."
        ),
    )


class GotOcr2Resource(BaseResource[GotOcr2Input, GotOcr2Output]):
    """GOT-OCR2 unified document optical character recognition.

    A single model covers plain text, tables, formulas, and multi-column
    layouts — replacing separate models for printed vs. handwritten text.
    Useful for OpImageOCR on diverse document types.
    """

    task_spec = OCR.Document.default

    def __init__(
        self,
        name: str = "stepfun-ai/GOT-OCR-2.0-hf",
        resource_manager: Any = None,
    ) -> None:
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[GotOcr2Input]:
        return GotOcr2Input

    @property
    def output_schema(self) -> Type[GotOcr2Output]:
        return GotOcr2Output

    @property
    def base_description(self) -> str:
        return (
            "GOT-OCR2 unified document OCR (580M parameters). "
            "Handles plain text, tables (→ Markdown), mathematical formulas (→ LaTeX), "
            "and scene text in a single model. Supports two modes: "
            "'ocr' for plain extraction and 'format' for structure-preserving output."
        )

    def _load_model(self) -> Any:
        from transformers import AutoProcessor, AutoModelForImageTextToText

        logger.info(f"[{self.name}] Loading GOT-OCR2 processor & model on device {self.device}...")
        processor = AutoProcessor.from_pretrained(self.name)
        model = AutoModelForImageTextToText.from_pretrained(
            self.name,
            low_cpu_mem_usage=True,
        )
        if self.device >= 0:
            import torch
            model = model.to(torch.float16).to(f"cuda:{self.device}")
        return {"model": model, "processor": processor}

    def _predict_batch_impl(self, inputs: List[GotOcr2Input]) -> List[GotOcr2Output]:
        import torch

        model = self._model["model"]
        processor = self._model["processor"]
        device = f"cuda:{self.device}" if self.device >= 0 else "cpu"

        outputs: List[GotOcr2Output] = []

        for inp in inputs:
            image = self._load_image(inp.image)

            model_inputs = processor(
                images=image,
                return_tensors="pt",
                format=(inp.ocr_type == "format"),
            ).to(device)

            with torch.no_grad():
                generated_ids = model.generate(
                    **model_inputs,
                    do_sample=False,
                    max_new_tokens=4096,
                )

            # Decode, skipping special tokens and the input prompt tokens
            input_len = model_inputs["input_ids"].shape[1]
            generated_ids = generated_ids[:, input_len:]
            text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

            outputs.append(GotOcr2Output(text=text))

        return outputs
