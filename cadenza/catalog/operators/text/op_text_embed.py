"""
OpTextEmbed — Text Embedding operator.

Bindings:  {"input": "string"}
Outputs:   [vector (float_list)]
op_type:   MAP

Stages:
  BinaryStage  (specialized)    : TextEmbedding.bge_m3      — BGE-M3, MTEB top-tier multilingual
  AlwaysStage  (general_purpose): TextEmbedding.multilingual — MiniLM multilingual fallback
"""
from __future__ import annotations

from cadenza.catalog.physical_operator import (
    AlwaysStage,
    BinaryStage,
    PhysicalOperator,
    ResourceBackend,
)
from cadenza.resource.tasks import TextEmbedding


def make_op_text_embed() -> PhysicalOperator:
    """Text Embedding: input text → dense vector.

    BinaryStage quality: vector column is non-null and non-empty.
    If BGE-M3 fails, falls back to multilingual MiniLM.
    """
    return PhysicalOperator(
        stages=[
            BinaryStage(
                role="specialized",
                backend=ResourceBackend(spec=TextEmbedding.bge_m3),
                input_col_map={"input": "text"},
                output_col_map={"embedding": "vector"},
                output_col="vector",
            ),
            AlwaysStage(
                role="general_purpose",
                backend=ResourceBackend(spec=TextEmbedding.multilingual),
                input_col_map={"input": "text"},
                output_col_map={"embedding": "vector"},
            ),
        ],
        op_type="MAP",
    )
