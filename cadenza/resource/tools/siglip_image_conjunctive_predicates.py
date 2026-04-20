"""SigLIP zero-shot conjunction of visual predicates.

Given an image and a LIST of natural-language visual predicates,
returns the conjunction confidence P(all_predicates_hold | image)
computed as ``min_k P(predicate_k holds | image)``.

Each per-predicate P is obtained from SigLIP with a POS vs NEG template
pair + softmax, the same calibration SigLIPImageBoolPredicateResource
uses. Taking the minimum matches the conjunction semantics (the chain
is only as strong as its weakest link) and keeps BO with a single
threshold to tune on the downstream FILTER.

Scope: visually grounded predicates (object, color, material, visible
feature). Pair with OpImageConjunctiveFilter to avoid N-way LLM cascade
blow-ups on conjunctive single-image filters.
"""
import logging
from typing import Any, List, Type

from pydantic import Field

from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import ImageConjunctivePredicates

logger = logging.getLogger(__name__)


class ImageConjunctivePredicatesInput(DictCompatibleModel):
    image: Any = Field(..., description="Image: URL, file path, or PIL Image.")
    predicates: List[str] = Field(
        ...,
        description=(
            "List of natural-language visual predicates to check jointly. "
            "Each predicate should describe a single VISIBLE attribute. "
            "The returned score is the MIN across the per-predicate "
            "P(holds) values (conjunction of independent attributes)."
        ),
    )


class ImageConjunctivePredicatesOutput(DictCompatibleModel):
    score: float = Field(
        ...,
        description=(
            "Conjunction confidence in [0, 1]: min over per-predicate "
            "SigLIP pos/neg softmax probabilities."
        ),
    )


class SigLIPImageConjunctivePredicatesResource(
    BaseResource[ImageConjunctivePredicatesInput, ImageConjunctivePredicatesOutput]
):
    task_spec = ImageConjunctivePredicates.default

    _POS_TEMPLATE = "a photo of {predicate}"
    _NEG_TEMPLATE = "a photo that does NOT satisfy {predicate}"

    def __init__(
        self,
        name: str = "google/siglip-so400m-patch14-384",
        resource_manager: Any = None,
    ) -> None:
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[ImageConjunctivePredicatesInput]:
        return ImageConjunctivePredicatesInput

    @property
    def output_schema(self) -> Type[ImageConjunctivePredicatesOutput]:
        return ImageConjunctivePredicatesOutput

    @property
    def base_description(self) -> str:
        return (
            "Conjunction of zero-shot visual predicates via SigLIP pos/neg "
            "softmax. Returns min-P(predicate_k holds | image) across the "
            "supplied predicate list."
        )

    def _load_model(self) -> Any:
        import torch
        from transformers import SiglipModel, SiglipProcessor

        logger.info(
            "[%s] Loading SigLIP for conjunctive predicates...", self.name,
        )
        processor = SiglipProcessor.from_pretrained(self.name)
        model = SiglipModel.from_pretrained(self.name)
        if self.device >= 0:
            model = model.to(torch.device(f"cuda:{self.device}"))
        return {"model": model, "processor": processor}

    def _predict_batch_impl(
        self, inputs: List[ImageConjunctivePredicatesInput]
    ) -> List[ImageConjunctivePredicatesOutput]:
        import torch

        model = self._model["model"]
        processor = self._model["processor"]
        device = f"cuda:{self.device}" if self.device >= 0 else "cpu"

        if not inputs:
            return []

        # Group inputs by the exact predicate tuple so rows sharing the
        # conjunction (the normal OpImageConjunctiveFilter case — a single
        # const_params['predicates'] applied to every row of the stage) go
        # into ONE forward pass. Within a group, sub-batch images to keep
        # GPU memory bounded. Per-row Python loops were the prior hot path
        # (~110ms/image × 500 = 55s); batching drops that to a few
        # hundred ms of GPU time.
        by_preds: dict = {}
        for idx, inp in enumerate(inputs):
            preds = list(inp.predicates or [])
            key = tuple(preds)
            by_preds.setdefault(key, []).append(idx)

        outputs: List[ImageConjunctivePredicatesOutput] = [None] * len(inputs)  # type: ignore[list-item]
        sub_batch = 64
        for preds_key, idxs in by_preds.items():
            predicates = list(preds_key)
            if not predicates:
                for j in idxs:
                    outputs[j] = ImageConjunctivePredicatesOutput(score=0.0)
                continue

            texts: List[str] = []
            for pred in predicates:
                texts.append(self._POS_TEMPLATE.format(predicate=pred))
                texts.append(self._NEG_TEMPLATE.format(predicate=pred))

            for start in range(0, len(idxs), sub_batch):
                chunk_idxs = idxs[start : start + sub_batch]
                images = [self._load_image(inputs[i].image) for i in chunk_idxs]
                processed = processor(
                    text=texts, images=images,
                    return_tensors="pt", padding="max_length",
                ).to(device)
                with torch.no_grad():
                    result = model(**processed)
                # logits_per_image: [B, 2*N]. Reshape to [B, N, 2] → softmax on the
                # text axis → P(pos) per (image, predicate). Conjunction = row-wise min.
                logits = result.logits_per_image.view(
                    len(chunk_idxs), len(predicates), 2,
                )
                pos_probs = torch.softmax(logits, dim=2)[:, :, 0]
                conj_scores = pos_probs.min(dim=1).values.cpu().tolist()
                for pos_in_chunk, j in enumerate(chunk_idxs):
                    outputs[j] = ImageConjunctivePredicatesOutput(
                        score=float(conj_scores[pos_in_chunk]),
                    )

        return outputs
