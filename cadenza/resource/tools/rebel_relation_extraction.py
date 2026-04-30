"""mREBEL Multilingual Relation & Event Extraction resource.

mREBEL extends REBEL with 400+ relation types across 18 languages.
Extracts (head, relation, tail) triplets from free text using seq2seq.
Suitable for both OpTextRelEx and OpTextEvent.

Model: Babelscape/mrebel-large
"""
import re
import logging
from typing import Any, List, Type

import torch
from pydantic import Field
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import RelationExtraction

logger = logging.getLogger(__name__)


class Triplet(DictCompatibleModel):
    head: str = Field(..., description="The subject / head entity of the relation.")
    relation: str = Field(..., description="The relation type connecting head and tail (e.g., 'country of birth', 'employer').")
    tail: str = Field(..., description="The object / tail entity of the relation.")


class RebelInput(DictCompatibleModel):
    text: str = Field(
        ...,
        description=(
            "The source text from which to extract relation triplets. "
            "Best results on 1–3 sentences. Longer texts are automatically chunked."
        ),
    )


class RebelOutput(DictCompatibleModel):
    triplets: List[Triplet] = Field(
        default_factory=list,
        description="Extracted (head, relation, tail) triplets from the input text.",
    )


def _parse_rebel_output(generated_text: str) -> List[Triplet]:
    """Parse REBEL's special-token output into structured triplets.

    REBEL generates text like:
        <triplet> head <subj> tail <obj> relation <triplet> ...
    """
    triplets: List[Triplet] = []
    # Split on <triplet> tokens; the first element before any <triplet> is discarded
    parts = re.split(r"<triplet>", generated_text)
    for part in parts:
        part = part.strip()
        if not part:
            continue
        # Each part looks like: "head <subj> tail <obj> relation"
        subj_split = re.split(r"<subj>", part, maxsplit=1)
        if len(subj_split) < 2:
            continue
        head = subj_split[0].strip()
        remainder = subj_split[1]
        obj_split = re.split(r"<obj>", remainder, maxsplit=1)
        if len(obj_split) < 2:
            continue
        tail = obj_split[0].strip()
        relation = obj_split[1].strip()
        if head and tail and relation:
            triplets.append(Triplet(head=head, relation=relation, tail=tail))
    return triplets


class RebelRelationExtractionResource(BaseResource[RebelInput, RebelOutput]):
    """Relation and event extraction using REBEL-large.

    Extracts structured (head, relation, tail) triplets from natural language text.
    Covers 200+ Wikidata relation types including biographical facts, locations,
    organizational relations, and event arguments — serving both OpTextRel and
    OpTextEvent use-cases.
    """

    task_spec = RelationExtraction.default

    def __init__(
        self,
        name: str = "Babelscape/mrebel-large",
        resource_manager: Any = None,
    ) -> None:
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[RebelInput]:
        return RebelInput

    @property
    def output_schema(self) -> Type[RebelOutput]:
        return RebelOutput

    @property
    def base_description(self) -> str:
        return (
            "REBEL relation and event extraction. "
            "Extracts structured (head, relation, tail) triplets from free text, "
            "covering 200+ relation/event types (e.g., 'country of birth', 'employer', "
            "'participant', 'located in'). Useful for knowledge graph construction, "
            "event extraction, and relation classification."
        )

    def _load_model(self) -> Any:
        logger.info(f"[{self.name}] Loading REBEL tokenizer & model on device {self.device}...")
        tokenizer = AutoTokenizer.from_pretrained(self.name)
        model = AutoModelForSeq2SeqLM.from_pretrained(self.name)
        if self.device >= 0:
            model = model.to(self.device)
        return {"tokenizer": tokenizer, "model": model}

    # Sub-batch ceiling for ``model.generate``. Empirically, mrebel-large
    # (~400M params, encoder-decoder, beam=3, max_length=256) at batch
    # size 32 fits in <8GB GPU memory and processes ~10-20 inputs/sec.
    # Without this, callers passing tens of thousands of texts (e.g., a
    # cars Q5 cascade with 69k complaints) lock the GPU on a single
    # ``generate()`` call for hours and emit zero progress logs.
    _SUB_BATCH = 32

    def _predict_batch_impl(self, inputs: List[RebelInput]) -> List[RebelOutput]:
        tokenizer = self._model["tokenizer"]
        model = self._model["model"]

        texts = [inp.text for inp in inputs]
        outputs: List[RebelOutput] = []
        n = len(texts)

        for start in range(0, n, self._SUB_BATCH):
            chunk_texts = texts[start : start + self._SUB_BATCH]

            encoded = tokenizer(
                chunk_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            )

            if self.device >= 0:
                encoded = {k: v.to(self.device) for k, v in encoded.items()}

            with torch.no_grad():
                generated_ids = model.generate(
                    input_ids=encoded["input_ids"],
                    attention_mask=encoded["attention_mask"],
                    num_beams=3,
                    max_length=256,
                )

            decoded = tokenizer.batch_decode(generated_ids, skip_special_tokens=False)
            for text in decoded:
                triplets = _parse_rebel_output(text)
                outputs.append(RebelOutput(triplets=triplets))

            # Log roughly every ~10% of total to keep the cascade alive
            # in operator logs (callers expect periodic heartbeat).
            if n > self._SUB_BATCH and (
                (start // self._SUB_BATCH) % max(1, (n // self._SUB_BATCH) // 10) == 0
            ):
                logger.info(
                    "[%s] sub-batch %d/%d (rows %d–%d of %d)",
                    self.name,
                    start // self._SUB_BATCH + 1,
                    (n + self._SUB_BATCH - 1) // self._SUB_BATCH,
                    start, min(start + self._SUB_BATCH, n) - 1, n,
                )

        return outputs
