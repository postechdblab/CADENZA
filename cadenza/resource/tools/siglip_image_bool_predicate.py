"""SigLIP zero-shot visual boolean predicate resource.

Answers "does this image satisfy the predicate?" as a calibrated
P(predicate holds | image), using SigLIP with a POS vs NEG template
pair and softmax over their logits.

This is the right primitive for conjunctive boolean visual filters
(e.g. "a pair of sports shoes AND yellow AND silver"), where each
atomic conjunct is a per-image visual question. Empirical observation:
plain SigLIP sigmoid scores for arbitrary single queries are almost
always near 0 and cannot be thresholded reliably. Comparing a POS
template against a NEG template and taking softmax produces
well-separated scores (e.g. gold mean 0.70 vs non-gold mean 0.07 on
color attributes in our ecomm benchmark).

Scope: visually grounded predicates — object category, color,
material, visible attribute, simple action/state. Brittle on abstract
or non-visible predicates ("expensive", "rare", "formal") — use an
LLM VQA operator for those instead.

Model: google/siglip-so400m-patch14-384 (shared with
SigLIPImageTextSimilarityResource).
"""
import logging
from typing import Any, List, Type

from pydantic import Field

from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import ImageBoolPredicate

logger = logging.getLogger(__name__)


class ImageBoolPredicateInput(DictCompatibleModel):
    image: Any = Field(..., description="Image: URL, file path, or PIL Image.")
    predicate: str = Field(
        ...,
        description=(
            "Natural-language visual predicate. The operator builds the "
            "POS template as 'a photo of {predicate}' and the NEG template "
            "as 'a photo that does NOT satisfy {predicate}'. Examples that "
            "work well: 'a pair of sports shoes', 'an item with prominent "
            "yellow color', 'a red car', 'a person wearing a helmet'. "
            "Avoid abstract/non-visible claims like 'expensive item' — "
            "those need an LLM VQA operator."
        ),
    )


class ImageBoolPredicateOutput(DictCompatibleModel):
    score: float = Field(
        ...,
        description="P(predicate holds | image) ∈ [0, 1] from pos/neg softmax.",
    )


class SigLIPImageBoolPredicateResource(
    BaseResource[ImageBoolPredicateInput, ImageBoolPredicateOutput]
):
    """Zero-shot visual Yes/No via SigLIP POS vs NEG softmax."""

    task_spec = ImageBoolPredicate.default

    # Share the exact same base model as SigLIPImageTextSimilarityResource
    # so both operators hit the same GPU cache slot.
    _POS_TEMPLATE = "a photo of {predicate}"
    _NEG_TEMPLATE = "a photo that does NOT satisfy {predicate}"

    def __init__(
        self,
        name: str = "google/siglip-so400m-patch14-384",
        resource_manager: Any = None,
    ) -> None:
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[ImageBoolPredicateInput]:
        return ImageBoolPredicateInput

    @property
    def output_schema(self) -> Type[ImageBoolPredicateOutput]:
        return ImageBoolPredicateOutput

    @property
    def base_description(self) -> str:
        return (
            "Zero-shot visual boolean predicate via SigLIP pos/neg softmax. "
            "Returns P(predicate holds | image) ∈ [0,1]. Use for "
            "conjunctive visual filters where each conjunct asks about "
            "a single visible attribute (object, color, material, "
            "visible feature). Not for abstract or non-visual claims."
        )

    def _load_model(self) -> Any:
        import torch
        from transformers import SiglipModel, SiglipProcessor

        logger.info("[%s] Loading SigLIP for bool predicate...", self.name)
        processor = SiglipProcessor.from_pretrained(self.name)
        model = SiglipModel.from_pretrained(self.name)
        if self.device >= 0:
            model = model.to(torch.device(f"cuda:{self.device}"))
        return {"model": model, "processor": processor}

    def _predict_batch_impl(
        self, inputs: List[ImageBoolPredicateInput]
    ) -> List[ImageBoolPredicateOutput]:
        import torch

        model = self._model["model"]
        processor = self._model["processor"]
        device = f"cuda:{self.device}" if self.device >= 0 else "cpu"

        if not inputs:
            return []

        # Group by predicate so rows sharing the same bool check (the
        # common case inside a single OpImageBoolPredicate node) go into
        # one forward pass. A single SigLIP call then processes all
        # images jointly vs POS/NEG templates, instead of one image at
        # a time in a Python loop.
        by_pred: dict = {}
        for idx, inp in enumerate(inputs):
            by_pred.setdefault(inp.predicate, []).append(idx)

        outputs: List[ImageBoolPredicateOutput] = [None] * len(inputs)  # type: ignore[list-item]
        sub_batch = 64
        for pred, idxs in by_pred.items():
            pos = self._POS_TEMPLATE.format(predicate=pred)
            neg = self._NEG_TEMPLATE.format(predicate=pred)
            for start in range(0, len(idxs), sub_batch):
                chunk_idxs = idxs[start : start + sub_batch]
                images = [self._load_image(inputs[i].image) for i in chunk_idxs]
                processed = processor(
                    text=[pos, neg],
                    images=images,
                    return_tensors="pt",
                    padding="max_length",
                ).to(device)
                with torch.no_grad():
                    result = model(**processed)
                # logits_per_image: [N, 2] → softmax across text dim → P(pos).
                probs = torch.softmax(result.logits_per_image, dim=1)[:, 0].cpu().tolist()
                for pos_in_chunk, j in enumerate(chunk_idxs):
                    outputs[j] = ImageBoolPredicateOutput(score=float(probs[pos_in_chunk]))

        return outputs
