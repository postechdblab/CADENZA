"""
OpImageEdit — Instruction-Based Image Editing operator.

Bindings:  {"input": "image (URL, path, or PIL Image)"}
Params:    instruction (str) — editing instruction (e.g. "make it grayscale", "rotate 90 degrees")
Outputs:   [image (PIL Image — the edited result)]
op_type:   MAP

Stages:
  BinaryStage  (specialized)    : ImageEditing.default — InstructPix2Pix (diffusion model)
  AlwaysStage  (general_purpose): FnBackend — PIL-based heuristic transformations
"""
from __future__ import annotations

import re

import pandas as pd

from cadenza.catalog.physical_operator import (
    AlwaysStage,
    BinaryStage,
    FnBackend,
    PhysicalOperator,
    ResourceBackend,
)
from cadenza.resource.tasks import ImageEditing


# ── specialized prepare ───────────────────────────────────────────────────────

def _spec_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Inject instruction from params for InstructPix2Pix."""
    params = df.attrs.get("_params", {})
    instruction = str(params.get("instruction", "enhance the image"))
    df = df.copy()
    df["instruction"] = instruction
    return df


def _spec_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Rename edited_image → image."""
    params = result.attrs.get("_params", {})
    if "edited_image" in raw.columns:
        result["image"] = raw["edited_image"].values
    return result


# ── GP (FnBackend) ────────────────────────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Inject instruction from params for PIL fallback."""
    params = df.attrs.get("_params", {})
    instruction = str(params.get("instruction", ""))
    df = df.copy()
    df["instruction"] = instruction
    return df


def _apply_pil_edit(img, instruction: str):
    """Apply PIL-based image transformations described in the instruction."""
    try:
        from PIL import Image, ImageFilter, ImageOps, ImageEnhance

        if not isinstance(img, Image.Image):
            return img

        result = img.copy()
        instr = instruction.lower()

        if "grayscale" in instr or "grey" in instr or "gray" in instr:
            result = ImageOps.grayscale(result).convert("RGB")

        blur_m = re.search(r"blur(?:\s+(\d+(?:\.\d+)?))?", instr)
        if blur_m:
            radius = float(blur_m.group(1)) if blur_m.group(1) else 2.0
            result = result.filter(ImageFilter.GaussianBlur(radius=radius))

        rotate_m = re.search(r"rotate\s+(-?\d+)", instr)
        if rotate_m:
            deg = float(rotate_m.group(1))
            result = result.rotate(deg, expand=True)

        if "flip horizontal" in instr or "mirror" in instr:
            result = ImageOps.mirror(result)
        elif "flip" in instr or "flip vertical" in instr:
            result = ImageOps.flip(result)

        brightness_m = re.search(r"brightness\s+(\d+(?:\.\d+)?)", instr)
        if brightness_m:
            factor = float(brightness_m.group(1))
            result = ImageEnhance.Brightness(result).enhance(factor)

        contrast_m = re.search(r"contrast\s+(\d+(?:\.\d+)?)", instr)
        if contrast_m:
            factor = float(contrast_m.group(1))
            result = ImageEnhance.Contrast(result).enhance(factor)

        sharpen_m = re.search(r"sharpen(?:\s+(\d+(?:\.\d+)?))?", instr)
        if sharpen_m:
            factor = float(sharpen_m.group(1)) if sharpen_m.group(1) else 2.0
            result = ImageEnhance.Sharpness(result).enhance(factor)

        resize_m = re.search(r"resize\s+(\d+)x(\d+)", instr)
        if resize_m:
            new_w, new_h = int(resize_m.group(1)), int(resize_m.group(2))
            result = result.resize((new_w, new_h), Image.LANCZOS)

        return result
    except Exception:
        return img


def _gp_fn(df: pd.DataFrame) -> pd.DataFrame:
    """PIL heuristic fallback: parse instruction and apply transformations."""
    edited = []
    for _, row in df.iterrows():
        img = row.get("input")
        instruction = str(row.get("instruction", ""))
        edited.append(_apply_pil_edit(img, instruction))
    df = df.copy()
    df["image"] = edited
    return df


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_image_edit() -> PhysicalOperator:
    """Instruction-Based Image Editing: input image + instruction (param) → edited image.

    BinaryStage quality: image column is non-null after InstructPix2Pix diffusion editing.
    Falls back to PIL heuristic transformations (grayscale, blur, rotate, flip,
    brightness, contrast, sharpen, resize) parsed from the instruction string.
    """
    return PhysicalOperator(
        stages=[
            BinaryStage(
                role="specialized",
                backend=ResourceBackend(spec=ImageEditing.default),
                input_col_map={"input": "image"},
                prepare_input_fn=_spec_prepare,
                post_process_fn=_spec_post,
                output_col="image",
            ),
            AlwaysStage(
                role="general_purpose",
                backend=FnBackend(fn=_gp_fn),
                prepare_input_fn=_gp_prepare,
            ),
        ],
        op_type="MAP",
    )
