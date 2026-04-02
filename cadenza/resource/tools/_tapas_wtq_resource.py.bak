"""Table Question Answering resource — WikiTableQuestions (WTQ) variant.

Uses TAPAS fine-tuned on WikiTableQuestions for complex, single-turn
table queries with aggregation (SUM, COUNT, AVERAGE). Complements
TapasSqaResource which handles sequential conversational table QA.
"""
import logging
import pandas as pd
from typing import Any, Dict, List, Tuple, Type

from pydantic import Field

from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import TableQA

logger = logging.getLogger(__name__)


class TapasWtqInput(DictCompatibleModel):
    question: str = Field(
        ...,
        description=(
            "A complex natural language question about the table "
            "(e.g., 'What is the total revenue for Q1 and Q2?'). "
            "Supports aggregation queries (SUM, COUNT, AVERAGE, MAX, MIN)."
        ),
    )
    table_data: Dict[str, List[Any]] = Field(
        ...,
        description=(
            "The table in column-oriented dictionary format. "
            "Use df.to_dict(orient='list') to generate this from a DataFrame."
        ),
    )


class TapasWtqOutput(DictCompatibleModel):
    answer: str = Field(
        ...,
        description="The computed answer derived from the selected table cells.",
    )
    coordinates: List[Tuple[int, int]] = Field(
        ...,
        description="List of (row_index, col_index) tuples for the selected answer cells.",
    )
    cells: List[str] = Field(
        ...,
        description="Raw text values of the selected cells.",
    )
    aggregation: str = Field(
        "",
        description=(
            "Aggregation operation applied to the selected cells "
            "(e.g., 'SUM', 'COUNT', 'AVERAGE', 'NONE')."
        ),
    )


class TapasWtqResource(BaseResource[TapasWtqInput, TapasWtqOutput]):
    """Table Question Answering using TAPAS fine-tuned on WikiTableQuestions.

    Handles complex single-turn table queries with numerical aggregations
    (SUM, COUNT, AVERAGE, MAX, MIN). Complements TapasSqaResource which
    is optimised for sequential conversational questions over tables.
    """

    task_spec = TableQA.wtq

    def __init__(
        self,
        name: str = "google/tapas-base-finetuned-wtq",
        resource_manager: Any = None,
    ) -> None:
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[TapasWtqInput]:
        return TapasWtqInput

    @property
    def output_schema(self) -> Type[TapasWtqOutput]:
        return TapasWtqOutput

    @property
    def base_description(self) -> str:
        return (
            "Table Question Answering tool using TAPAS fine-tuned on WikiTableQuestions (WTQ). "
            "Answers complex single-turn questions over tabular data, supporting aggregation "
            "operations (SUM, COUNT, AVERAGE, MAX, MIN). "
            "For sequential/conversational table QA, use TapasSqaResource."
        )

    def _load_model(self) -> Any:
        from transformers import pipeline  # type: ignore[import-untyped]

        logger.info(
            f"[{self.name}] Loading TAPAS WTQ pipeline on device {self.device}..."
        )
        return pipeline(
            "table-question-answering",
            model=self.name,
            device=self.device,
            truncation=True,
        )

    def _predict_batch_impl(
        self, inputs: List[TapasWtqInput]
    ) -> List[TapasWtqOutput]:
        outputs: List[TapasWtqOutput] = []

        for inp in inputs:
            try:
                table_df = pd.DataFrame(inp.table_data).astype(str)
            except Exception as exc:
                logger.error(f"Failed to build DataFrame from table_data: {exc}")
                outputs.append(
                    TapasWtqOutput(answer="Error", coordinates=[], cells=[], aggregation="")
                )
                continue

            result = self._model(table=table_df, query=inp.question)

            aggregation = result.get("aggregator", "")

            outputs.append(
                TapasWtqOutput(
                    answer=result.get("answer", ""),
                    coordinates=result.get("coordinates", []),
                    cells=result.get("cells", []),
                    aggregation=aggregation,
                )
            )

        return outputs
