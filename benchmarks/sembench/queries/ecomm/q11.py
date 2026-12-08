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

    # Merge image paths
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

    # Filters (text + image, all with "predominantly black" constraint).
    # Seed specs registered in operator_seeds.SPECS.
    footwear = styles_details.sem_filter("""
        You will receive an image and a description of a product.
        Determine whether the product can be worn on the feet, like shoes, sandals, flip-flops, ...
        The predominant color of the depicted product should be black.
        If there are multiple products in the picture, always refer to the most promiment one.
        The description of the product is as follows:
        {productDisplayName} {productDescriptors}""",
        seed_examples=load_filter_seeds(
            query_id=11, op_id="filter_footwear",
            df=styles_details, data_dir=data_dir,
        ),
    )
    bottomwear = styles_details.sem_filter("""
        You will receive an image and a description of a product.
        Determine whether the product can be worn on the lower part of the body, like pants, shorts, skirts, ...
        The predominant color of the depicted product should be black.
        Do not consider swimwear.
        If there are multiple products in the picture, always refer to the most promiment one.
        The description of the product is as follows:
        {productDisplayName} {productDescriptors}""",
        seed_examples=load_filter_seeds(
            query_id=11, op_id="filter_bottomwear",
            df=styles_details, data_dir=data_dir,
        ),
    )
    topwear = styles_details.sem_filter("""
        You will receive an image and a description of a product.
        Determine whether the product can be worn on the upper part of the body, like t-shirts, shirts, pullovers, hoodies, but still require some sort of clothing on the lower body, which means, e.g., not a dress.
        The predominant color of the depicted product should be black.
        Do not consider swimwear.
        If there are multiple products in the picture, always refer to the most promiment one.
        The description of the product is as follows:
        {productDisplayName} {productDescriptors}""",
        seed_examples=load_filter_seeds(
            query_id=11, op_id="filter_topwear",
            df=styles_details, data_dir=data_dir,
        ),
    )
    # reset_index after boolean pre-filter so LOTUS cascade sampling positional
    # access (.loc[[i]]) doesn't KeyError on the gappy index (same fix as lotus q11).
    accessories = styles_details[styles_details["price"] <= 500].reset_index(drop=True)
    accessories = accessories.sem_filter("""
        You will receive an image and a description of a product.
        Determine whether the product a watch or some jewellery or a bag.
        A bag might be a handbag or a (gym) backpack or some other type of bag.
        If there are multiple products in the picture, always refer to the most promiment one.
        The description of the product is as follows:
        {productDisplayName} {productDescriptors}""",
        seed_examples=load_filter_seeds(
            query_id=11, op_id="filter_accessories",
            df=accessories, data_dir=data_dir,
        ),
    )

    # Perform joins (same brand, chained).
    processed_1 = footwear.sem_join(
        accessories,
        """
     You will receive a description and an image of two products. Determine whether they are from the same brand.
     The description of the first product is as follows: {productDisplayName:left} {productDescriptors:left}.
     And the image of the first product is {images:left}.
     The description of the second product is as follows: {productDisplayName:right} {productDescriptors:right}.
     And the image of the first product is {images:right}
    """,
        seed_examples=load_join_seeds(
            query_id=11, op_id="join_shoe_accessory",
            left_df=footwear, right_df=accessories,
            data_dir=data_dir,
        ),
    )
    processed_1.rename(
        mapper=lambda x: x.replace(":", "_"), axis="columns", inplace=True
    )

    processed_2 = bottomwear.sem_join(
        topwear,
        """
     You will receive a description and an image of two products. Determine whether they are from the same brand.
     The description of the first product is as follows: {productDisplayName:left} {productDescriptors:left}.
     And the image of the first product is {images:left}.
     The description of the second product is as follows: {productDisplayName:right} {productDescriptors:right}.
     And the image of the first product is {images:right}
    """,
        seed_examples=load_join_seeds(
            query_id=11, op_id="join_bottom_top",
            left_df=bottomwear, right_df=topwear,
            data_dir=data_dir,
        ),
    )
    processed_2.rename(
        mapper=lambda x: x.replace(":", "_"), axis="columns", inplace=True
    )

    # Third join: merged (shoe, accessory) ⋈ merged (bottom, top) — both
    # sides carry id_left/id_right. Cascaded loader reads main-GT quads
    # and resolves across both materialized merged dfs.
    processed = processed_1.sem_join(
        processed_2,
        """
     You will receive a description and an image of two products. Determine whether they are from the same brand.
     The description of the first product is as follows: {productDisplayName_right:left} {productDescriptors_right:left}.
     And the image of the first product is {images_right:left}.
     The description of the second product is as follows: {productDisplayName_left:right} {productDescriptors_left:right}.
     And the image of the first product is {images_left:right}
    """,
        seed_examples=load_cascaded_join_seeds(
            query_id=11, op_id="join_merged_merged",
            left_df=processed_1, right_df=processed_2,
            data_dir=data_dir,
        ),
    )

    processed["id"] = (
        processed["id_left:left"].astype("str")
        + "-"
        + processed["id_left:right"].astype("str")
        + "-"
        + processed["id_right:right"].astype("str")
        + "-"
        + processed["id_right:left"].astype("str")
    )
    return processed["id"]
