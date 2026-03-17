"""
OpImageDepth — Monocular Depth Estimation operator.

Bindings:  {"input": "image (URL, path, or PIL Image)"}
Outputs:   [depth_map (vector), min_depth (float), max_depth (float)]
op_type:   MAP

Stages:
  AlwaysStage (specialized): DepthEstimation.small — Depth Anything V2 Small
"""
from __future__ import annotations

import pandas as pd

from cadenza.catalog.physical_operator import (
    AlwaysStage,
    PhysicalOperator,
    ResourceBackend,
)
from cadenza.resource.tasks import DepthEstimation


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_image_depth() -> PhysicalOperator:
    """Depth Estimation: input image → (depth_map, min_depth, max_depth).

    Produces a normalised depth map as a flat float list plus the min/max values.
    """
    return PhysicalOperator(
        stages=[
            AlwaysStage(
                role="specialized",
                backend=ResourceBackend(spec=DepthEstimation.small),
                input_col_map={"input": "image"},
            ),
        ],
        op_type="MAP",
    )
