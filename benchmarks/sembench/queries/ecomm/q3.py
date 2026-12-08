# Extracted from SemBench-CADENZA; see benchmarks/sembench/SOURCE.md.
import os
import pandas as pd
import sys
from .common import prepare_styles_details

def run(data_dir: str):
    styles_details = prepare_styles_details(data_dir, filter_apparel=False)

    # print productDisplayName and productDescriptors for debugging
    print(styles_details[["productDisplayName", "productDescriptors"]])

    processed = styles_details.sem_map(
        user_instruction=(
            "Extract the brand name from the following product information.\n"
            "- productDisplayName: {productDisplayName}\n"
            "- productDescriptors: {productDescriptors}\n"
            "Answer with only the brand name (e.g., Nike, Reebok, Puma)."
        ),
        suffix="category",
    )

    return processed[["id", "category"]]
