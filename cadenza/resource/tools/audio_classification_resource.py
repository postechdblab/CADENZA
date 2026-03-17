"""Audio event classification resource.

Uses Audio Spectrogram Transformer (AST) fine-tuned on AudioSet to classify
non-speech audio into 527 sound categories (music, nature, vehicles, etc.).
"""
import logging
from typing import Any, Dict, List, Optional, Type

import numpy as np
from pydantic import Field

from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import AudioClassification

logger = logging.getLogger(__name__)


class AudioClassificationInput(DictCompatibleModel):
    audio: Any = Field(
        ...,
        description=(
            "Audio input to classify. Accepts: file path (str), URL (str), "
            "raw numpy array (float32, 16 kHz mono), or bytes."
        ),
    )
    top_k: int = Field(
        5,
        description="Number of top predicted sound categories to return. Default is 5.",
    )


class AudioClassificationOutput(DictCompatibleModel):
    label: str = Field(
        ...,
        description="The top predicted AudioSet sound category.",
    )
    score: float = Field(
        ...,
        description="Confidence score (0.0–1.0) for the top predicted category.",
    )
    all_scores: Dict[str, float] = Field(
        default_factory=dict,
        description="Dictionary of {label: score} for the top-k predicted categories.",
    )


class AudioClassificationResource(BaseResource[AudioClassificationInput, AudioClassificationOutput]):
    """Audio event classification using Audio Spectrogram Transformer (AST).

    Classifies audio clips into 527 AudioSet categories including music,
    speech, environmental sounds, vehicles, and more. Distinct from Whisper
    (which focuses on speech-to-text transcription).
    """

    task_spec = AudioClassification.default

    def __init__(
        self,
        name: str = "MIT/ast-finetuned-audioset-10-10-0.4593",
        resource_manager: Any = None,
    ) -> None:
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[AudioClassificationInput]:
        return AudioClassificationInput

    @property
    def output_schema(self) -> Type[AudioClassificationOutput]:
        return AudioClassificationOutput

    @property
    def base_description(self) -> str:
        return (
            "Audio event classification using Audio Spectrogram Transformer (AST) "
            "fine-tuned on AudioSet. Classifies audio clips into 527 sound categories "
            "such as music, speech, vehicles, animals, and environmental sounds."
        )

    def _load_model(self) -> Any:
        from transformers import pipeline  # type: ignore[import-untyped]

        logger.info(
            f"[{self.name}] Loading audio classification pipeline on device {self.device}..."
        )
        return pipeline(
            "audio-classification",
            model=self.name,
            device=self.device,
        )

    @staticmethod
    def _load_audio(audio_input: Any, target_sr: int = 16_000) -> np.ndarray:
        """Load audio and return float32 mono numpy array at target_sr Hz."""
        if isinstance(audio_input, np.ndarray):
            arr = audio_input.astype(np.float32)
            if arr.ndim > 1:
                arr = arr.mean(axis=0)
            return arr

        if isinstance(audio_input, bytes):
            import io
            import soundfile as sf  # type: ignore[import-untyped]

            arr, sr = sf.read(io.BytesIO(audio_input), dtype="float32")
        elif isinstance(audio_input, str) and (
            audio_input.startswith("http://") or audio_input.startswith("https://")
        ):
            import io

            import requests  # type: ignore[import-untyped]
            import soundfile as sf  # type: ignore[import-untyped]

            resp = requests.get(audio_input, timeout=30)
            resp.raise_for_status()
            arr, sr = sf.read(io.BytesIO(resp.content), dtype="float32")
        else:
            import soundfile as sf  # type: ignore[import-untyped]

            arr, sr = sf.read(audio_input, dtype="float32")

        if arr.ndim > 1:
            arr = arr.mean(axis=1)

        if sr != target_sr:
            try:
                import librosa  # type: ignore[import-untyped]

                arr = librosa.resample(arr, orig_sr=sr, target_sr=target_sr)
            except ImportError:
                import math

                ratio = target_sr / sr
                n_out = math.ceil(len(arr) * ratio)
                x_old = np.linspace(0, 1, len(arr))
                x_new = np.linspace(0, 1, n_out)
                arr = np.interp(x_new, x_old, arr).astype(np.float32)

        return arr.astype(np.float32)

    def _predict_batch_impl(
        self, inputs: List[AudioClassificationInput]
    ) -> List[AudioClassificationOutput]:
        outputs: List[AudioClassificationOutput] = []

        for inp in inputs:
            audio_array = self._load_audio(inp.audio)

            results = self._model(audio_array, top_k=inp.top_k)
            # results is a list of dicts [{"label": str, "score": float}, ...]

            if not results:
                outputs.append(
                    AudioClassificationOutput(label="", score=0.0, all_scores={})
                )
                continue

            top = results[0]
            all_scores = {r["label"]: float(r["score"]) for r in results}

            outputs.append(
                AudioClassificationOutput(
                    label=top["label"],
                    score=float(top["score"]),
                    all_scores=all_scores,
                )
            )

        return outputs
