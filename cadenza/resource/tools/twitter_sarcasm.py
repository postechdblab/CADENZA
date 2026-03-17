import torch
from typing import List, Type, Any
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import TextClassification

import logging
logger = logging.getLogger(__name__)

class SarcasmInput(DictCompatibleModel):
    text: str = Field(
        ..., 
        description="The conversation context. Concatenate tweets if necessary (e.g., 'tweet1 + tweet2')."
    )

class SarcasmOutput(DictCompatibleModel):
    label: str = Field(
        ..., 
        description="Detected sarcasm label: 'Sarcastic' or 'Normal'"
    )
    raw_label: str = Field(
        ..., 
        description="Raw output from the model (e.g., 'derison', 'normal')"
    )

class TwitterSarcasmResource(BaseResource[SarcasmInput, SarcasmOutput]):
    task_spec = TextClassification.Sarcasm.default

    def __init__(self, name="mrm8488/t5-base-finetuned-sarcasm-twitter", resource_manager=None):
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[SarcasmInput]:
        return SarcasmInput

    @property
    def output_schema(self) -> Type[SarcasmOutput]:
        return SarcasmOutput

    @property
    def base_description(self) -> str:
        return (
            "Detects sarcasm in Twitter conversations using a fine-tuned T5 model. "
            "Treats classification as a text generation task. "
            "Returns 'Sarcastic' (for 'derison') or 'Normal'."
        )

    def _load_model(self) -> Any:
        logger.info(f"[{self.name}] Loading T5 model on device {self.device}...")
        
        tokenizer = AutoTokenizer.from_pretrained(self.name)
        model = AutoModelForSeq2SeqLM.from_pretrained(self.name)
        
        if self.device >= 0:
            model = model.to(self.device)
            
        return {"tokenizer": tokenizer, "model": model}

    def _predict_batch_impl(self, inputs: List[SarcasmInput]) -> List[SarcasmOutput]:
        tokenizer = self._model["tokenizer"]
        model = self._model["model"]
        
        texts = [i.text + ' </s>' for i in inputs]
        
        input_encodings = tokenizer(
            texts, 
            return_tensors='pt', 
            padding=True, 
            truncation=True,
            max_length=512
        )
        
        input_ids = input_encodings.input_ids
        if self.device >= 0:
            input_ids = input_ids.to(self.device)

        with torch.no_grad():
            outputs = model.generate(input_ids=input_ids, max_length=10)

        decoded_results = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        
        final_results = []
        for raw in decoded_results:
            clean_raw = raw.strip()

            if "derison" in clean_raw:
                label = "Sarcastic"
            else:
                label = "Normal"
            
            final_results.append(SarcasmOutput(
                label=label,
                raw_label=clean_raw
            ))
            
        return final_results