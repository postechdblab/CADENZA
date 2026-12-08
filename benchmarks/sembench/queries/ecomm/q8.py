# Extracted from SemBench-CADENZA; see benchmarks/sembench/SOURCE.md.
from operator import itemgetter
import os
import pandas as pd
from lotus.dtype_extensions import ImageArray
from .common import prepare_styles_details
from .operator_seeds import load_join_seeds


def run(data_dir: str):
    # Gold truth measures length on the RAW description.value (HTML markup
    # included), matching `character_length(productDescriptors.description.value)`
    # in the ground-truth SQL and the LOTUS dialect. Applying the length
    # threshold after HTML stripping drops borderline rows — at sf=500 this
    # loses the only qualifying row.
    raw_details = pd.read_parquet(os.path.join(data_dir, 'styles_details.parquet'))
    raw_len = raw_details['productDescriptors'].apply(
        lambda x: len(x['description']['value'])
        if isinstance(x, dict) and x.get('description') and x['description'].get('value')
        else 0
    )
    keep_ids = set(raw_details.loc[raw_len >= 3000, 'id'].astype(str))

    styles_details = prepare_styles_details(data_dir, filter_apparel=False)
    styles_details = styles_details[styles_details['id'].astype(str).isin(keep_ids)].reset_index(drop=True)

    image_mapping = pd.read_parquet(os.path.join(data_dir, 'image_mapping.parquet'))

    # image_mapping = image_mapping[image_mapping['id'].astype('int').isin(styles_details['id'])]
    image_mapping['images']  = ImageArray(image_mapping.filename.apply(lambda s: os.path.join(data_dir, 'images', s)))

    join_instruction = '''
     The image {images:right} fits the description: {productDisplayName:left} {productDescriptors:left}
    '''

    # oracle_skip=False: gold is a metadata self-join (description length
    # ≥ 3000) while the NL predicate asks "does this image fit the
    # description" — semantics do not line up, so oracle would mark
    # many pairs positive that aren't in gold. LOTUS F1=0.20 (P=0.11/
    # R=1.0) confirms the divergence.
    processed = styles_details.sem_join(
        image_mapping,
        join_instruction=join_instruction,
        oracle_skip=False,
        seed_examples=load_join_seeds(
            query_id=8, op_id="join",
            left_df=styles_details, right_df=image_mapping,
            data_dir=data_dir,
        ),
    )

    processed['id'] = processed['id:left'].astype('str') + '-' + processed['id:right'].astype('str')
    return processed['id']
