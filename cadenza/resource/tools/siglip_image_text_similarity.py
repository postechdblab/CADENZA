"""SigLIP image-text cross-modal similarity resource.

Computes cosine similarity between an image and a text query using SigLIP.
Unlike zero-shot classification (which picks from fixed labels), this
returns a continuous relevance score for any image-text pair.

Model: google/siglip-so400m-patch14-384
"""
import logging
from typing import Any, List, Type

from pydantic import Field

from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import ImageTextSimilarity

logger = logging.getLogger(__name__)


class ImageTextSimInput(DictCompatibleModel):
    image: Any = Field(..., description="Image: URL, file path, or PIL Image.")
    query: str = Field(..., description="Text query to compare against the image.")


class ImageTextSimOutput(DictCompatibleModel):
    score: float = Field(..., description="Similarity score (0.0–1.0).")


class SigLIPImageTextSimilarityResource(
    BaseResource[ImageTextSimInput, ImageTextSimOutput]
):
    """Image-text cross-modal similarity using SigLIP-so400m.

    Returns a continuous similarity score between an image and a text query.
    Useful for image-text matching, cross-modal retrieval, and semantic join.
    """

    task_spec = ImageTextSimilarity.default

    def __init__(
        self,
        name: str = "google/siglip-so400m-patch14-384",
        resource_manager: Any = None,
    ) -> None:
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[ImageTextSimInput]:
        return ImageTextSimInput

    @property
    def output_schema(self) -> Type[ImageTextSimOutput]:
        return ImageTextSimOutput

    @property
    def base_description(self) -> str:
        return (
            "Image-text cross-modal similarity using SigLIP-so400m. "
            "Returns a relevance score (0–1) between an image and a text query. "
            "Useful for image-text matching, cross-modal retrieval, and semantic join."
        )

    def _load_model(self) -> Any:
        import torch
        from transformers import SiglipModel, SiglipProcessor

        logger.info("[%s] Loading SigLIP for image-text similarity...", self.name)
        processor = SiglipProcessor.from_pretrained(self.name)
        model = SiglipModel.from_pretrained(self.name)
        if self.device >= 0:
            model = model.to(torch.device(f"cuda:{self.device}"))
        return {"model": model, "processor": processor}

    def _predict_batch_impl(
        self, inputs: List[ImageTextSimInput]
    ) -> List[ImageTextSimOutput]:
        import torch

        model = self._model["model"]
        processor = self._model["processor"]
        device = f"cuda:{self.device}" if self.device >= 0 else "cpu"

        if not inputs:
            return []

        # Group inputs by query so rows sharing the same text (the usual
        # oracle-ranking case — one instruction, many images) go into a
        # single forward pass. Within each query group we sub-batch images
        # to bound GPU memory for very large scorings.
        by_query: dict = {}
        for idx, inp in enumerate(inputs):
            by_query.setdefault(inp.query, []).append(idx)

        outputs: List[ImageTextSimOutput] = [None] * len(inputs)  # type: ignore[list-item]
        sub_batch = 64  # ~220KB per 384-px image × 64 = ~14MB, well under GPU budget
        for query, idxs in by_query.items():
            for start in range(0, len(idxs), sub_batch):
                chunk_idxs = idxs[start : start + sub_batch]
                images = [self._load_image(inputs[i].image) for i in chunk_idxs]
                # SigLIP's text encoder has a hard 64-token context.
                # Raw LLM-generated callers (e.g. AFlow workflows) do not
                # truncate long descriptions before passing them in, which
                # blows up inside the tokenizer with
                # ``ValueError: Sequence length must be less than
                # max_position_embeddings``. Truncate at the processor so
                # the tool stays robust regardless of caller.
                processed = processor(
                    text=[query],
                    images=images,
                    return_tensors="pt",
                    padding="max_length",
                    truncation=True,
                    max_length=64,
                ).to(device)
                with torch.no_grad():
                    result = model(**processed)
                # logits_per_image: [N, 1] when single text; sigmoid → independent P.
                probs = torch.sigmoid(result.logits_per_image[:, 0]).cpu().tolist()
                for pos, j in enumerate(chunk_idxs):
                    outputs[j] = ImageTextSimOutput(score=float(probs[pos]))

        return outputs
