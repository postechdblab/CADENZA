
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Union, Annotated, Tuple, get_origin, get_args
from pydantic import BaseModel, Field, ConfigDict


@dataclass(frozen=True)
class CategoricalParamSpec:
    type: Literal["categorical"] = "categorical"
    choices: List[str] = field(default_factory=list)
    description: Optional[str] = None
    style: Optional[str] = None

@dataclass(frozen=True)
class StringParamSpec:
    type: Literal["string"] = "string"
    pattern: Optional[str] = None
    description: Optional[str] = None

@dataclass(frozen=True)
class StringListParamSpec:
    type: Literal["string_list"] = "string_list"
    item_pattern: Optional[str] = None
    min_items: Optional[int] = None
    max_items: Optional[int] = None
    description: Optional[str] = None
    style: Optional[str] = None

ConstParamSpec = Union[CategoricalParamSpec, StringParamSpec, StringListParamSpec]


class FloatParamSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["float"] = "float"
    low: float
    high: float

class IntParamSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["int"] = "int"
    low: int
    high: int
    step: int = 1

TunableParamSpec = Annotated[Union[FloatParamSpec, IntParamSpec], Field(discriminator="type")]
ParamSpace = Dict[str, TunableParamSpec]

def _flatten_runtime_types(tp) -> list[type]:
    origin = get_origin(tp)

    if origin is Annotated:
        return _flatten_runtime_types(get_args(tp)[0])

    if origin is Union:
        out: list[type] = []
        for a in get_args(tp):
            out.extend(_flatten_runtime_types(a))
        return out

    if origin is not None:
        return [origin]

    if isinstance(tp, type):
        return [tp]

    return []

_TUNABLE_RUNTIME_TYPES = tuple(set(_flatten_runtime_types(TunableParamSpec)))
