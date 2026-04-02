from typing import List, Type, Any
from pydantic import Field
from transformers import pipeline
from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import DocumentQA

import logging
logger = logging.getLogger(__name__)

class DocQaInput(DictCompatibleModel):
    image: Any = Field(..., description="Document image to analyze (Invoice, Form, Receipt, etc.). Accepts URL, file path, or PIL Image.")
    question: str = Field(..., description="Question to ask about the document (e.g., 'What is the invoice number?').")

class DocQaOutput(DictCompatibleModel):
    answer: str = Field(..., description="The extracted answer text.")
    score: float = Field(..., description="Confidence score of the answer.")

class LayoutLmDocumentQaResource(BaseResource[DocQaInput, DocQaOutput]):
    task_spec = DocumentQA.default

    def __init__(self, name="impira/layoutlm-document-qa", resource_manager=None):
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[DocQaInput]:
        return DocQaInput

    @property
    def output_schema(self) -> Type[DocQaOutput]:
        return DocQaOutput

    @property
    def base_description(self) -> str:
        return (
            "LayoutLM Document QA model. "
            "Extracts specific information from document images by understanding both "
            "text content and visual layout structure. "
            "Requires 'tesseract-ocr' installed on the system."
        )

    def _load_model(self) -> Any:
        logger.info(f"[{self.name}] Loading LayoutLM pipeline on device {self.device}...")
        # Note: This pipeline internally uses 'pytesseract' to extract words and bounding boxes.
        return pipeline(
            "document-question-answering",
            model=self.name,
            device=self.device
        )

    def _predict_batch_impl(self, inputs: List[DocQaInput]) -> List[DocQaOutput]:
        pipeline_obj = self._model
        outputs = []
        
        # The pipeline processes one (image, question) pair at a time efficiently enough.
        # We handle them sequentially to ensure robust error handling per document.
        for item in inputs:
            image = self._load_image(item.image)
            
            # Inference
            # Result format: [{'score': 0.99, 'answer': '...', ...}]
            result = pipeline_obj(image=image, question=item.question)
            
            # Handle list return (top_k=1 default)
            top_result = result[0] if isinstance(result, list) else result
                
            outputs.append(DocQaOutput(
                answer=top_result['answer'],
                score=top_result['score']
            ))
            
        return outputs