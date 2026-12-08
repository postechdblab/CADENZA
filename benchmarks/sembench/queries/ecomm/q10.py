# Extracted from SemBench-CADENZA; see benchmarks/sembench/SOURCE.md.
from operator import itemgetter
import os
import pandas as pd
from lotus.dtype_extensions import ImageArray
from .common import prepare_styles_details
from .operator_seeds import (
    load_cascaded_join_seeds, load_filter_seeds, load_join_seeds,
)


def run(data_dir: str):
    # Load data
    styles_details = prepare_styles_details(data_dir, filter_apparel=False)
    image_mapping = pd.read_parquet(
        os.path.join(data_dir, "image_mapping.parquet")
    )

    # Pre-filter data
    styles_details = styles_details[
        (styles_details["baseColour"].isin(["Black", "Blue", "Red", "White"]))
        & (styles_details["price"] <= 1000)
    ]
    styles_details["id"] = styles_details["id"].astype("int")
    image_mapping["image_id"] = image_mapping["id"].astype("int")
    styles_details = styles_details.merge(
        image_mapping, left_on="id", right_on="image_id", suffixes=("", "_img")
    )
    styles_details["images"] = ImageArray(
        styles_details.filename.apply(
            lambda s: os.path.join(data_dir, "images", s)
        )
    )
    styles_details = styles_details.reset_index(drop=True)

    # Filters (image-based category classification). Seed specs
    # registered in operator_seeds.SPECS.
    footwear = styles_details.sem_filter(
        "The image depicts a (pair of) shoe(s), sandal(s), flip-flop(s). If there are multiple products in the picture, always refer to the most promiment one. {images}",
        seed_examples=load_filter_seeds(
            query_id=10, op_id="filter_footwear",
            df=styles_details, data_dir=data_dir,
        ),
    )
    bottomwear = styles_details.sem_filter(
        "The image depicts a piece of apparel that can be worn on the lower part of the body, like pants, shorts, skirts, ... If there are multiple products in the picture, always refer to the most promiment one. {images}",
        seed_examples=load_filter_seeds(
            query_id=10, op_id="filter_bottomwear",
            df=styles_details, data_dir=data_dir,
        ),
    )
    topwear = styles_details.sem_filter(
        "The image depicts a piece of apparel that can be worn on the upper part of the body, like t-shirts, shirts, pullovers, hoodies, but still require some sort of clothing on the lower body, which means, e.g., not a dress. If there are multiple products in the picture, always refer to the most promiment one. {images}",
        seed_examples=load_filter_seeds(
            query_id=10, op_id="filter_topwear",
            df=styles_details, data_dir=data_dir,
        ),
    )

    # First join: footwear ⋈ bottomwear on "same primary color + same brand".
    processed = footwear.sem_join(
        bottomwear,
        """
        The images depict products with the same primary base color, e.g., both are black, both are white, and both products are from the same brand.
        The description of the first product is {productDisplayName:left} {productDescriptors:left} and the image of the first product is {images:left}.
        The description of the second product is {productDisplayName:right} {productDescriptors:right} and the image of the second product is {images:right}
        """,
        oracle_skip=False,
        seed_examples=load_join_seeds(
            query_id=10, op_id="join_shoe_bottom",
            left_df=footwear, right_df=bottomwear,
            data_dir=data_dir,
        ),
    )
    processed.rename(
        mapper=lambda x: x.replace(":", "_"), axis="columns", inplace=True
    )

    # Second join: merged (shoe, bottom) ⋈ topwear. Cascaded: left_df
    # carries id_left (shoe) + id_right (bottom); right_df carries id
    # (top). Loader uses main-GT shoe-bottom-top triples.
    processed = processed.sem_join(
        topwear,
        """
        The images depict products with the same primary base color, e.g., both are black, both are white, and both products are from the same brand.
        The description of the first product is {productDisplayName_right} {productDescriptors_right} and the image of the first product is {images_right}.
        The description of the second product is {productDisplayName} {productDescriptors} and the image of the second product is {images}
        """,
        oracle_skip=False,
        seed_examples=load_cascaded_join_seeds(
            query_id=10, op_id="join_merged_top",
            left_df=processed, right_df=topwear,
            data_dir=data_dir,
        ),
    )

    processed["id"] = (
        processed["id_left"].astype("str")
        + "-"
        + processed["id_right"].astype("str")
        + "-"
        + processed["id"].astype("str")
    )
    return processed["id"]
