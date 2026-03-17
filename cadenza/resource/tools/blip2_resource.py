"""BLIP-2 unified image captioning and visual question answering resource.

BLIP-2 (Bootstrapping Language-Image Pre-training 2nd Generation) connects a
frozen image encoder to a frozen LLM via a lightweight Querying Transformer (Q-Former).
It achieves SOTA captioning and VQA with 54× fewer parameters than Flamingo-80B.

A single model instance handles both tasks:
- No question  →  image captioning
- With question →  visual question answering

Model: Salesforce/blip2-opt-2.7b (2.7B total parameters)
"""
import logging
from typing import Any, List, Optional, Type

from pydantic import Field

from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import ImageCaptioning, VisualQA

logger = logging.getLogger(__name__)


class Blip2Input(DictCompatibleModel):
    image: Any = Field(
        ...,
        description="Image to process. Accepts URL string, file path, or PIL Image.",
    )
    question: Optional[str] = Field(
        None,
        description=(
            "Optional question about the image. "
            "If provided, the model answers the question (VQA mode). "
            "If omitted, the model generates a descriptive caption."
        ),
    )


class Blip2Output(DictCompatibleModel):
    text: str = Field(
        ...,
        description=(
            "Generated text: a descriptive caption when no question is given, "
            "or a concise answer when a question is provided."
        ),
    )


class Blip2Resource(BaseResource[Blip2Input, Blip2Output]):
    """BLIP-2 image captioning and visual question answering.

    A single model covers both OpImageCap (captioning) and OpImageVQA tasks.
    Significantly more capable than BLIP-base, especially for complex scenes
    and open-ended questions.
    """

    @classmethod
    def get_variants(cls):
        return {
            ImageCaptioning.strong: cls(name="Salesforce/blip2-opt-2.7b"),
            VisualQA.strong:        cls(name="Salesforce/blip2-opt-2.7b"),
        }

    def __init__(
        self,
        name: str = "Salesforce/blip2-opt-2.7b",
        resource_manager: Any = None,
    ) -> None:
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[Blip2Input]:
        return Blip2Input

    @property
    def output_schema(self) -> Type[Blip2Output]:
        return Blip2Output

    @property
    def base_description(self) -> str:
        return (
            "BLIP-2 image captioning and visual question answering. "
            "Pass an image for automatic caption generation, or include a question "
            "for open-ended visual QA. More capable than BLIP-base for complex "
            "scenes, fine-grained descriptions, and multi-step reasoning."
        )

    def _load_model(self) -> Any:
        import torch
        from transformers import Blip2Processor, Blip2ForConditionalGeneration

        logger.info(f"[{self.name}] Loading BLIP-2 processor & model on device {self.device}...")
        processor = Blip2Processor.from_pretrained(self.name)

        load_kwargs: dict = {"torch_dtype": torch.float16}
        if self.device >= 0:
            # Try 8-bit quantisation to reduce VRAM usage (~6 GB → ~3 GB)
            try:
                import bitsandbytes  # noqa: F401
                load_kwargs["load_in_8bit"] = True
                load_kwargs["device_map"] = {"": self.device}
                logger.info(f"[{self.name}] Using 8-bit quantisation (bitsandbytes).")
            except ImportError:
                logger.info(f"[{self.name}] bitsandbytes not available; loading in fp16.")
                load_kwargs["device_map"] = {"": f"cuda:{self.device}"}
        else:
            load_kwargs["torch_dtype"] = torch.float32
            load_kwargs["device_map"] = {"": "cpu"}

        model = Blip2ForConditionalGeneration.from_pretrained(self.name, **load_kwargs)
        return {"model": model, "processor": processor}

    def _predict_batch_impl(self, inputs: List[Blip2Input]) -> List[Blip2Output]:
        import torch

        model = self._model["model"]
        processor = self._model["processor"]
        device = f"cuda:{self.device}" if self.device >= 0 else "cpu"

        outputs: List[Blip2Output] = []

        for inp in inputs:
            image = self._load_image(inp.image)

            if inp.question:
                # VQA mode: prepend question as a prompt
                prompt = f"Question: {inp.question} Answer:"
                model_inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)
            else:
                # Captioning mode: no text prompt
                model_inputs = processor(images=image, return_tensors="pt").to(device)

            with torch.no_grad():
                generated_ids = model.generate(
                    **model_inputs,
                    max_new_tokens=50,
                )

            generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
            outputs.append(Blip2Output(text=generated_text))

        return outputs
