"""
dtype_extensions/audio.py
──────────────────────────────
AudioArray — pandas ExtensionArray that tags a column as audio modality.

Stores file paths (strings) verbatim; its only job is to expose a dtype
named ``"audio"`` so that Cadenza's planner / plan_validator can
recognise the column as audio-bearing and route it to audio operators
(OpAudioCls, OpAudioTextSim, OpAudioSenti, etc.).

LOTUS ships ``ImageArray``; there is no official LOTUS AudioArray, so we
provide our own parallel implementation. Consumers call it exactly the
same way::

    df["Audio"] = AudioArray(df["AudioPath"])

The actual audio-bytes loading happens inside
``cadenza.orchestrator._value_to_content_part`` which already handles
local audio paths (``.wav``/``.mp3``/...) by base64-encoding them into
an ``AudioContent`` part for multimodal LLM calls.
"""
from __future__ import annotations

import sys
from typing import Any, Sequence

import numpy as np
import pandas as pd
from pandas.api.extensions import ExtensionArray, ExtensionDtype


class AudioDtype(ExtensionDtype):
    """Pandas ExtensionDtype tagging a column as audio."""

    name = "audio"
    type = str
    na_value = None

    @classmethod
    def construct_array_type(cls):
        return AudioArray


class AudioArray(ExtensionArray):
    """ExtensionArray of audio references (file paths, URLs, or bytes).

    Thin wrapper around an object array — we intentionally avoid loading
    audio bytes eagerly. Loading is performed lazily by the orchestrator
    when the value is converted into an ``AudioContent`` ContentPart.
    """

    def __init__(self, values):
        self._data = np.asarray(values, dtype=object)
        self._dtype = AudioDtype()

    def __getitem__(self, item):
        result = self._data[item]
        if isinstance(item, (int, np.integer)):
            return result
        return AudioArray(result)

    def __setitem__(self, key, value) -> None:
        if isinstance(key, np.ndarray):
            if key.dtype == bool:
                key = np.where(key)[0]
            key = key.tolist()
        if isinstance(key, (int, np.integer)):
            key = [key]
        if isinstance(key, slice):
            key = range(*key.indices(len(self)))
        if hasattr(value, "__iter__") and not isinstance(value, (str, bytes)):
            for idx, val in zip(key, value):
                self._data[idx] = val
        else:
            for idx in key:
                self._data[idx] = value

    def isna(self) -> np.ndarray:
        return pd.isna(self._data)

    def take(self, indices: Sequence[int], allow_fill: bool = False, fill_value=None) -> "AudioArray":
        result = self._data.take(indices, axis=0)
        if allow_fill and fill_value is not None:
            result[np.asarray(indices) == -1] = fill_value
        return AudioArray(result)

    def copy(self) -> "AudioArray":
        return AudioArray(self._data.copy())

    @classmethod
    def _concat_same_type(cls, to_concat: Sequence["AudioArray"]) -> "AudioArray":
        combined = np.concatenate([arr._data for arr in to_concat])
        return cls._from_sequence(combined)

    @classmethod
    def _from_sequence(cls, scalars, dtype=None, copy=False):
        if copy:
            scalars = np.array(scalars, dtype=object, copy=True)
        return cls(scalars)

    def __len__(self) -> int:
        return len(self._data)

    def __eq__(self, other) -> np.ndarray:  # type: ignore[override]
        if isinstance(other, AudioArray):
            return np.array(
                [a == b for a, b in zip(self._data, other._data)], dtype=bool
            )
        if hasattr(other, "__iter__") and not isinstance(other, str):
            if len(other) != len(self):
                return np.repeat(False, len(self))
            return np.array(
                [a == b for a, b in zip(self._data, other)], dtype=bool
            )
        return np.array([a == other for a in self._data], dtype=bool)

    @property
    def dtype(self) -> AudioDtype:
        return self._dtype

    @property
    def nbytes(self) -> int:
        return sum(sys.getsizeof(v) for v in self._data if v)

    def __repr__(self) -> str:
        preview = [repr(v) if v is not None else "None" for v in self._data[:3]]
        return f"AudioArray([{', '.join(preview)}{', ...' if len(self._data) > 3 else ''}])"

    def _formatter(self, boxed: bool = False):
        return lambda x: f"<Audio: {x}>" if x is not None else "None"

    def to_numpy(self, dtype=None, copy=False, na_value=None) -> np.ndarray:
        result = np.empty(len(self), dtype=object)
        result[:] = self._data
        return result

    def __array__(self, dtype=None) -> np.ndarray:
        return self.to_numpy(dtype=dtype)
