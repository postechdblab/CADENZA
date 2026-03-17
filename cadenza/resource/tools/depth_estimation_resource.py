"""Monocular depth estimation resource.

Uses Depth Anything V2 (DINOv2 backbone) to predict dense depth maps
from single RGB images. get_variants() exposes Small/Base/Large sizes.
"""
import logging
from typing import Any, Dict, List, Type

from pydantic import Field

from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import DepthEstimation

logger = logging.getLogger(__name__)


class DepthEstimationInput(DictCompatibleModel):
    image: Any = Field(
        ...,
        description="Input image for depth estimation. Accepts a URL, file path, or PIL Image object.",
    )


class DepthEstimationOutput(DictCompatibleModel):
    depth_map: List[List[float]] = Field(
        ...,
        description=(
            "2-D depth map as a nested list of floats (rows × cols). "
            "Higher values indicate greater distance from the camera (relative scale)."
        ),
    )
    min_depth: float = Field(
        ...,
        description="Minimum depth value in the predicted map.",
    )
    max_depth: float = Field(
        ...,
        description="Maximum depth value in the predicted map.",
    )


class DepthEstimationResource(BaseResource[DepthEstimationInput, DepthEstimationOutput]):
    """Monocular depth estimation using Depth Anything V2.

    Predicts a dense, relative depth map from a single RGB image.
    Trained on 62M+ real unlabeled images and 595K synthetic images.
    Use get_variants() for Small (fast) / Large (accurate) trade-offs.
    """

    def __init__(
        self,
        name: str = "depth-anything/Depth-Anything-V2-Small-hf",
        resource_manager: Any = None,
    ) -> None:
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[DepthEstimationInput]:
        return DepthEstimationInput

    @property
    def output_schema(self) -> Type[DepthEstimationOutput]:
        return DepthEstimationOutput

    @property
    def base_description(self) -> str:
        return (
            "Monocular depth estimation using Depth Anything V2 (DINOv2 backbone). "
            "Predicts a dense relative depth map from a single RGB image. "
            "Useful for 3D scene understanding, robotics, augmented reality, and autonomous navigation."
        )

    @classmethod
    def get_variants(cls) -> Dict["DepthEstimation", "DepthEstimationResource"]:
        return {
            DepthEstimation.small: cls(name="depth-anything/Depth-Anything-V2-Small-hf"),
            DepthEstimation.base:  cls(name="depth-anything/Depth-Anything-V2-Base-hf"),
            DepthEstimation.large: cls(name="depth-anything/Depth-Anything-V2-Large-hf"),
        }

    def _load_model(self) -> Any:
        from transformers import pipeline  # type: ignore[import-untyped]

        logger.info(
            f"[{self.name}] Loading depth estimation pipeline on device {self.device}..."
        )
        return pipeline(
            "depth-estimation",
            model=self.name,
            device=self.device,
        )

    def _predict_batch_impl(
        self, inputs: List[DepthEstimationInput]
    ) -> List[DepthEstimationOutput]:
        outputs: List[DepthEstimationOutput] = []

        for inp in inputs:
            image = self._load_image(inp.image)
            result = self._model(image)

            # The pipeline returns a dict with a 'predicted_depth' tensor
            # and a 'depth' PIL image (visualisation). We use 'predicted_depth'.
            depth_tensor = result["predicted_depth"]

            # Convert to plain Python nested list
            try:
                depth_array = depth_tensor.squeeze().numpy().tolist()
            except AttributeError:
                # Already a list/numpy when run on CPU without torch
                import numpy as np

                depth_array = (
                    depth_tensor.tolist()
                    if hasattr(depth_tensor, "tolist")
                    else depth_tensor
                )

            # Flatten to compute min/max regardless of nesting level
            flat = (
                [v for row in depth_array for v in (row if isinstance(row, list) else [row])]
                if isinstance(depth_array[0], list)
                else depth_array
            )
            min_d = float(min(flat))
            max_d = float(max(flat))

            outputs.append(
                DepthEstimationOutput(
                    depth_map=depth_array if isinstance(depth_array[0], list) else [depth_array],
                    min_depth=min_d,
                    max_depth=max_d,
                )
            )

        return outputs
