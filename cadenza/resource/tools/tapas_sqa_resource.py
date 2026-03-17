import logging
import pandas as pd
from typing import List, Type, Any, Dict, Tuple, Union
from pydantic import BaseModel, Field
from transformers import pipeline
from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import TableQA

logger = logging.getLogger(__name__)

class TapasInput(DictCompatibleModel):
    question: str = Field(
        ..., 
        description="The natural language question to ask about the table (e.g., 'Who had the highest score?')."
    )
    table_data: Dict[str, List[Any]] = Field(
        ..., 
        description="The table data in dictionary format (column-oriented). Use `df.to_dict(orient='list')` to generate this."
    )

class TapasOutput(DictCompatibleModel):
    """
    Output containing the answer extracted from the table cells.
    """
    answer: str = Field(
        ..., 
        description="The aggregated answer text derived from the selected cells."
    )
    coordinates: List[Tuple[int, int]] = Field(
        ..., 
        description="List of (row_index, column_index) tuples indicating the cells containing the answer."
    )
    cells: List[str] = Field(
        ..., 
        description="The raw text values of the selected cells."
    )

class TapasSqaResource(BaseResource[TapasInput, TapasOutput]):
    task_spec = TableQA.sqa

    def __init__(self, name="google/tapas-base-finetuned-sqa", resource_manager=None):
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[TapasInput]:
        return TapasInput

    @property
    def output_schema(self) -> Type[TapasOutput]:
        return TapasOutput

    @property
    def base_description(self) -> str:
        return (
            "Table Question Answering (Table QA) tool based on TAPAS. "
            "Answers natural language questions by selecting relevant cells from a provided table (DataFrame). "
            "Fine-tuned on the SQA (Sequential Question Answering) dataset."
        )

    def _load_model(self) -> Any:
        logger.info(f"[{self.name}] Loading TAPAS Table QA pipeline on device {self.device}...")
        
        return pipeline(
            "table-question-answering",
            model=self.name,
            device=self.device,
            truncation=True
        )

    def _predict_batch_impl(self, inputs: List[TapasInput]) -> List[TapasOutput]:
        outputs = []
        
        for inp in inputs:
            try:
                table_df = pd.DataFrame(inp.table_data)
                table_df = table_df.astype(str) 
                
            except Exception as e:
                logger.error(f"Failed to convert table_data to DataFrame: {e}")
                outputs.append(TapasOutput(answer="Error", coordinates=[], cells=[]))
                continue

            result = self._model(table=table_df, query=inp.question)
            
            outputs.append(TapasOutput(
                answer=result.get('answer', ""),
                coordinates=result.get('coordinates', []),
                cells=result.get('cells', [])
            ))
            
        return outputs