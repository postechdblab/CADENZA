# Extracted from SemBench-CADENZA; see benchmarks/sembench/SOURCE.md.
import os
import pandas as pd
from lotus.dtype_extensions import ImageArray
from .operator_seeds import load_filter_seeds


def run(data_dir: str):
    # Load data
    image_mapping = pd.read_parquet(os.path.join(data_dir, 'image_mapping.parquet'))
    image_mapping['images']  = ImageArray(image_mapping.filename.apply(lambda s: os.path.join(data_dir, 'images', s)))

    # Filter data
    # oracle_skip=False: NL predicate ("predominantly yellow and silver")
    # is a visual judgement, but gold is metadata list-intersection on
    # baseColour/colour1/colour2 with exact strings 'Yellow' and 'Silver'.
    # LOTUS F1=0.16 (P=0.09/R=0.80) confirms oracle would over-predict
    # relative to gold — merging those positives injects FPs.
    filtered = image_mapping.sem_filter(
        user_instruction='The image shows a (pair of) sports shoe(s) that feature the colors yellow and silver. {images}',
        oracle_skip=False,
        seed_examples=load_filter_seeds(
            query_id=2, op_id="filter",
            df=image_mapping, data_dir=data_dir,
        ),
    )

    return filtered['id']
