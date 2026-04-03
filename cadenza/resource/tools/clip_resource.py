from typing import List, Type, Any
from pydantic import Field
from transformers import CLIPProcessor, CLIPModel
from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import ZeroShotImageClassification

import logging
logger = logging.getLogger(__name__)

class ClipInput(DictCompatibleModel):
    image: Any = Field(..., description="Image to classify. Accepts URL, file path, or PIL Image.")
    candidate_labels: List[str] = Field(..., description="A list of text labels to classify the image against (e.g., ['cat', 'dog']).")

class LabelScore(DictCompatibleModel):
    label: str = Field(..., description="The candidate label.")
    score: float = Field(..., description="The probability score (0.0 - 1.0) for this label.")

class ClipOutput(DictCompatibleModel):
    predictions: List[LabelScore] = Field(..., description="List of labels with their corresponding confidence scores, sorted by score.")

class ClipResource(BaseResource[ClipInput, ClipOutput]):
    def __init__(self, name="openai/clip-vit-large-patch14", resource_manager=None):
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[ClipInput]:
        return ClipInput

    @property
    def output_schema(self) -> Type[ClipOutput]:
        return ClipOutput

    @property
    def base_description(self) -> str:
        return (
            "Zero-shot image classification via CLIP or SigLIP. "
            "Matches an image against a list of user-provided text labels and returns "
            "confidence scores for each label."
        )

    @classmethod
    def get_variants(cls):
        return {
            ZeroShotImageClassification.default: cls(name="google/siglip-so400m-patch14-384"),
            ZeroShotImageClassification.laion:   cls(name="laion/CLIP-ViT-H-14-laion2B-s32B-b79K"),
            ZeroShotImageClassification.clip_base: cls(name="openai/clip-vit-base-patch32"),
        }

    def _load_model(self) -> Any:
        if "siglip" in self.name.lower():
            from transformers import SiglipProcessor, SiglipModel
            logger.info(f"[{self.name}] Loading SigLIP model & processor on device {self.device}...")
            processor = SiglipProcessor.from_pretrained(self.name)
            model = SiglipModel.from_pretrained(self.name)
        else:
            logger.info(f"[{self.name}] Loading CLIP model & processor on device {self.device}...")
            processor = CLIPProcessor.from_pretrained(self.name)
            model = CLIPModel.from_pretrained(self.name)

        if self.device >= 0:
            model = model.to(f"cuda:{self.device}")

        return {"model": model, "processor": processor, "is_siglip": "siglip" in self.name.lower()}

    def _predict_batch_impl(self, inputs: List[ClipInput]) -> List[ClipOutput]:
        import torch
        model = self._model["model"]
        processor = self._model["processor"]
        is_siglip = self._model["is_siglip"]
        device = f"cuda:{self.device}" if self.device >= 0 else "cpu"

        outputs = []

        for item in inputs:
            image = self._load_image(item.image)
            labels = item.candidate_labels

            processed_inputs = processor(
                text=labels,
                images=image,
                return_tensors="pt",
                padding=True,
            ).to(device)

            with torch.no_grad():
                result = model(**processed_inputs)

            if is_siglip:
                # SigLIP uses sigmoid (independent binary classification per label)
                logits = result.logits_per_image  # shape: [1, num_labels]
                probs = torch.sigmoid(logits)
                # Normalise so scores sum to 1 for comparability
                probs = probs / (probs.sum(dim=1, keepdim=True) + 1e-8)
            else:
                # CLIP uses softmax
                logits = result.logits_per_image  # shape: [1, num_labels]
                probs = logits.softmax(dim=1)

            prob_list = probs[0].tolist()
            label_scores = [LabelScore(label=label, score=score) for label, score in zip(labels, prob_list)]
            label_scores.sort(key=lambda x: x.score, reverse=True)

            outputs.append(ClipOutput(predictions=label_scores))

        return outputs
