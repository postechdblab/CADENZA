# Extracted from SemBench-CADENZA; see benchmarks/sembench/SOURCE.md.
import os
import pandas as pd
from .operator_seeds import load_filter_seeds


def run(data_dir: str):
    # Load data
    styles_details = pd.read_parquet(os.path.join(data_dir, 'styles_details.parquet'))
    styles_details = styles_details.reset_index(drop=True)

    # Filter data
    # TODO: productDescriptors contains sub-columns and should only access 'productDescriptors.description.value'
    filtered = styles_details.sem_filter(
        user_instruction='The product is a backpack from Reebok: {productDisplayName} {productDescriptors}',
        seed_examples=load_filter_seeds(
            query_id=1, op_id="filter",
            df=styles_details, data_dir=data_dir,
        ),
    )

    return filtered['id']
