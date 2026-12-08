# Extracted from SemBench-CADENZA; see benchmarks/sembench/SOURCE.md.
import os
import pandas as pd
from lotus.dtype_extensions import ImageArray
from .common import prepare_styles_details
from .operator_seeds import load_filter_seeds


def run(data_dir: str):
    # Load data
    styles_details = prepare_styles_details(data_dir, filter_apparel=False)
    image_mapping = pd.read_parquet(os.path.join(data_dir, 'image_mapping.parquet'))
    styles_details['id'] = styles_details['id'].astype('int')
    image_mapping['image_id'] = image_mapping['id'].astype('int')
    styles_details = styles_details.merge(image_mapping, left_on='id', right_on='image_id', suffixes=('', '_img'))
    styles_details['images'] = ImageArray(
        styles_details.filename.apply(lambda s: os.path.join(data_dir, 'images', s))
    )
    styles_details = styles_details.reset_index(drop=True)

    # oracle_skip=False: gold is an 8-predicate metadata conjunction
    # (gender, usage, articleType, baseColour, sleeve length, neck,
    # pattern, season); NL is a fuzzy customer request. LOTUS F1=0.48
    # (P=0.33/R=0.83) — oracle over-predicts relative to gold, merge
    # would inject FPs.
    filtered = styles_details.sem_filter(
        oracle_skip=False,
        seed_examples=load_filter_seeds(
            query_id=13, op_id="filter",
            df=styles_details, data_dir=data_dir,
        ),
        user_instruction='''
        You will receive a description of what a customer is looking for together with an image and a textual description of the product.
        Determine if they both match.

        I am looking for a running shirt for men with a round neck and short sleeves,
        preferably in blue or black, but not bright colors like white.
        Also definitely not green.
        It should be suitable for outdoor running in warm weather.
        If the t-shirt is not green, it should at least feature a striped design.

        The product has the following image {images} and textual description {productDisplayName} {productDescriptors}
    ''')

    return filtered['id']
