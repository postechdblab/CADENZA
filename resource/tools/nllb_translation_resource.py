import logging
from typing import List, Type, Any
from pydantic import BaseModel, Field
from transformers import pipeline
from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import Translation

logger = logging.getLogger(__name__)

class NllbTranslationInput(DictCompatibleModel):
    text: str = Field(
        ..., 
        description="The text to translate."
    )
    src_lang: str = Field(
        ..., 
        description="Source language code (FLORES-200 format, e.g., 'eng_Latn', 'kor_Hang'). If unsure, use 'eng_Latn' for English or 'kor_Hang' for Korean."
    )
    tgt_lang: str = Field(
        ..., 
        description="Target language code (FLORES-200 format, e.g., 'kor_Hang', 'fra_Latn', 'jpn_Jpan')."
    )

class NllbTranslationOutput(DictCompatibleModel):
    translated_text: str = Field(
        ..., 
        description="The translated text in the target language."
    )

class NllbTranslationResource(BaseResource[NllbTranslationInput, NllbTranslationOutput]):
    task_spec = Translation.default

    def __init__(self, name="facebook/nllb-200-distilled-600M", resource_manager=None):
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[NllbTranslationInput]:
        return NllbTranslationInput

    @property
    def output_schema(self) -> Type[NllbTranslationOutput]:
        return NllbTranslationOutput

    @property
    def base_description(self) -> str:
        return (
            "Multilingual Machine Translation tool based on NLLB-200 (No Language Left Behind). "
            "Supports high-quality translation between 200+ languages including low-resource languages. "
            "Requires FLORES-200 language codes (e.g., 'eng_Latn', 'kor_Hang')."
        )

    def _load_model(self) -> Any:
        logger.info(f"[{self.name}] Loading NLLB Translation pipeline on device {self.device}...")
        
        return pipeline(
            "translation",
            model=self.name,
            device=self.device,
            src_lang="eng_Latn",
            tgt_lang="kor_Hang",
            truncation=True
        )

    def _predict_batch_impl(self, inputs: List[NllbTranslationInput]) -> List[NllbTranslationOutput]:
        outputs = []
        
        for inp in inputs:
            result = self._model(
                inp.text, 
                src_lang=inp.src_lang, 
                tgt_lang=inp.tgt_lang
            )
            
            translated_text = result[0]['translation_text']
            
            outputs.append(NllbTranslationOutput(
                translated_text=translated_text
            ))
            
        return outputs