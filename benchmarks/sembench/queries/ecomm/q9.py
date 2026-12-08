# Extracted from SemBench-CADENZA; see benchmarks/sembench/SOURCE.md.
from operator import itemgetter
import os
import pandas as pd
from lotus.dtype_extensions import ImageArray
from .common import prepare_styles_details
from .operator_seeds import load_join_seeds


def run(data_dir: str):
    # Load data
    styles_details = prepare_styles_details(data_dir, filter_apparel=False)
    image_mapping = pd.read_parquet(
        os.path.join(data_dir, "image_mapping.parquet")
    )

    # Pre-filter data
    styles_details = styles_details[
        styles_details["baseColour"].isin(["Black", "Blue", "Red", "White", "Orange", "Green"])
        & (styles_details["colour1"] == "")
        & (styles_details["colour2"] == "")
        & (styles_details["price"] < 800)
    ]
    image_mapping = image_mapping[
        image_mapping["id"].astype("int").isin(styles_details["id"])
    ]
    image_mapping["images"] = ImageArray(
        image_mapping.filename.apply(
            lambda s: os.path.join(data_dir, "images", s)
        )
    )

    # Reset index for approximate policy
    if '_policy' in globals() and globals()['_policy'] == 'approximate':
        image_mapping = image_mapping.reset_index(drop=True)

    # Self-join
    join_instruction = """
     Determine whether both images display objects of the same category
     (e.g., both are shoes, both are bags, etc.) and whether these objects
     share the same dominant surface color. Disregard any logos, text, or
     printed graphics on the objects. There might be other objects in the
     images. Only focus on the main object. Base your comparison solely on
     object type and overall surface color: {images:left} {images:right}
    """

    # oracle_skip=False: NL "same category + same dominant color" is
    # slightly looser than gold (articleType equality + baseColour
    # equality); oracle would mark near-category pairs positive that
    # gold rejects. Cadenza plan already outperforms LOTUS (0.52 vs
    # 0.35), so treating oracle NL judgement as authoritative would
    # drag quality toward LOTUS's ceiling.
    processed = image_mapping.sem_join(
        image_mapping,
        join_instruction=join_instruction,
        oracle_skip=False,
        seed_examples=load_join_seeds(
            query_id=9, op_id="join",
            left_df=image_mapping, right_df=image_mapping,
            data_dir=data_dir,
        ),
    )

    processed = processed[processed["id:left"] != processed["id:right"]]

    processed["id"] = (
        processed["id:left"].astype("str")
        + "-"
        + processed["id:right"].astype("str")
    )
    return processed["id"]
