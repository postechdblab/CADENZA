import torch
from typing import List, Type, Any
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import GrammarCorrection

import logging
logger = logging.getLogger(__name__)

class GrammarInput(DictCompatibleModel):
    text: str = Field(
        ..., 
        description="The text with potential grammatical errors to be corrected."
    )

class GrammarOutput(DictCompatibleModel):
    corrected_text: str = Field(
        ..., 
        description="The grammatically corrected version of the input text."
    )

class GrammarCorrectionResource(BaseResource[GrammarInput, GrammarOutput]):
    def __init__(self, name="vennify/t5-base-grammar-correction", resource_manager=None):
        super().__init__(name, resource_manager)

    @classmethod
    def get_variants(cls):
        return {
            GrammarCorrection.default: cls(name="vennify/t5-base-grammar-correction"),
            GrammarCorrection.large:   cls(name="pszemraj/flan-t5-large-grammar-synthesis"),
        }

    @property
    def input_schema(self) -> Type[GrammarInput]:
        return GrammarInput

    @property
    def output_schema(self) -> Type[GrammarOutput]:
        return GrammarOutput

    @property
    def base_description(self) -> str:
        return (
            "Grammar Correction tool based on T5. "
            "Corrects grammatical errors in English sentences. "
            "Trained on the JFLEG dataset."
        )

    def _load_model(self) -> Any:
        logger.info(f"[{self.name}] Loading T5 grammar model on device {self.device}...")
        
        tokenizer = AutoTokenizer.from_pretrained(self.name)
        model = AutoModelForSeq2SeqLM.from_pretrained(self.name)
        
        if self.device >= 0:
            model = model.to(self.device)
            
        return {"tokenizer": tokenizer, "model": model}

    def _predict_batch_impl(self, inputs: List[GrammarInput]) -> List[GrammarOutput]:
        tokenizer = self._model["tokenizer"]
        model = self._model["model"]

        # vennify/t5-base uses "grammar: " prefix; pszemraj/flan-t5 takes direct input
        if self.name.startswith("pszemraj/"):
            prefixed_texts = [i.text for i in inputs]
        else:
            prefixed_texts = [f"grammar: {i.text}" for i in inputs]
        
        encoded = tokenizer(
            prefixed_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )
        
        if self.device >= 0:
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            
        with torch.no_grad():
            outputs = model.generate(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
                num_beams=5, 
                min_length=1,
                max_length=128,
                early_stopping=True
            )
            
        decoded_texts = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        
        results = []
        for text in decoded_texts:
            results.append(GrammarOutput(corrected_text=text))
            
        return results