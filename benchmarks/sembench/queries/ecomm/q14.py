# Extracted from SemBench-CADENZA; see benchmarks/sembench/SOURCE.md.
from operator import itemgetter
import os
import pandas as pd
from lotus.dtype_extensions import ImageArray
from .common import prepare_styles_details
from .operator_seeds import (
    load_filter_seeds, load_join_seeds,
)


def run(data_dir: str):
    # Load data
    styles_details = prepare_styles_details(data_dir, filter_apparel=False)
    image_mapping = pd.read_parquet(os.path.join(data_dir, 'image_mapping.parquet'))
    image_mapping['images'] = ImageArray(
        image_mapping.filename.apply(lambda s: os.path.join(data_dir, 'images', s))
    )

    # Pre-filter (price < 130)
    styles_details = styles_details[styles_details.apply(lambda row: row['price'] < 130, axis=1)]
    styles_details['id'] = styles_details['id'].astype(int)
    image_mapping['id'] = image_mapping['id'].astype(int)
    styles_details = styles_details.reset_index(drop=True)
    image_mapping = image_mapping.reset_index(drop=True)

    # Semantic filter — image depicts white socks
    image_mapping = image_mapping.sem_filter(
        'The image {images} depicts white socks',
        seed_examples=load_filter_seeds(
            query_id=14, op_id="filter_white_socks",
            df=image_mapping, data_dir=data_dir,
        ),
    )

    # Semantic join — image fits product description. image_mapping.id
    # equals styles_details.id (same underlying product), so join-same_id
    # spec turns the main GT (single-col ids) into (id, id) seed pairs.
    processed = styles_details.sem_join(image_mapping, '''
     The image {images} fits the description: {productDisplayName} {productDescriptors}
    ''',
        seed_examples=load_join_seeds(
            query_id=14, op_id="join",
            left_df=styles_details, right_df=image_mapping,
            data_dir=data_dir,
        ),
    )

    # Per-product best-match (K=1 per product id)
    processed = processed.sem_topk('''
     The image {images} fits the description: {productDisplayName} {productDescriptors}
    ''', K=1, group_by='id:left')

    processed['id'] = processed['id:right'].astype('str')
    return processed['id']
