# Extracted from SemBench-CADENZA; see benchmarks/sembench/SOURCE.md.
from operator import itemgetter
import os
import pandas as pd
from .common import prepare_styles_details
from .operator_seeds import load_join_seeds


def run(data_dir: str):
    # Load data
    styles_details = prepare_styles_details(data_dir, filter_apparel=False)

    # Pre-filter data
    styles_details = styles_details[styles_details['price'] <= 500]

    # Self-join
    join_instruction = '''
     You will be given two product descriptions. Do both product descriptions describe
     products of the same category from the same brand, e.g., both are t-shirts from Adidas?

     The first product description is:
     {productDisplayName:left} - {productDescriptors:left}

     The second product description is:
     {productDisplayName:right} - {productDescriptors:right}
    '''

    processed = styles_details.sem_join(
        styles_details,
        join_instruction=join_instruction,
        seed_examples=load_join_seeds(
            query_id=7, op_id="join",
            left_df=styles_details, right_df=styles_details,
            data_dir=data_dir,
        ),
    )

    processed['id'] = processed['id:left'].astype('str') + '-' + processed['id:right'].astype('str')
    return processed['id']
