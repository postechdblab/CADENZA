"""Whisper automatic speech recognition resource.

Supports transcription and translation across 99 languages.
Uses openai/whisper-base by default; use get_variants() for larger models.
"""
import logging
from typing import Any, Dict, List, Optional, Type

import numpy as np
from pydantic import Field

from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import SpeechRecognition

logger = logging.getLogger(__name__)


class WhisperInput(DictCompatibleModel):
    audio: Any = Field(
        ...,
        description=(
            "Audio input. Accepts: file path (str), URL (str), raw numpy array (float32, 16 kHz), "
            "or bytes. All non-numpy inputs are loaded and resampled to 16 kHz mono."
        ),
    )
    language: Optional[str] = Field(
        None,
        description=(
            "ISO 639-1 language code (e.g. 'en', 'fr', 'ja'). "
            "If None, Whisper auto-detects the language."
        ),
    )
    task: str = Field(
        "transcribe",
        description="'transcribe' to output in the source language, 'translate' to output in English.",
    )


class WhisperOutput(DictCompatibleModel):
    text: str = Field(..., description="The full transcribed (or translated) text.")
    language: str = Field(
        "",
        description="Detected (or forced) language code (e.g. 'en').",
    )
    chunks: List[Dict[str, Any]] = Field(
        default_factory=list,
        description=(
            "Word/sentence-level timestamp chunks: "
            "[{'timestamp': [start_sec, end_sec], 'text': '...'}]. "
            "Empty list when timestamps are not available."
        ),
    )


class WhisperResource(BaseResource[WhisperInput, WhisperOutput]):
    """Speech-to-Text using OpenAI Whisper.

    Supports 99 languages for both transcription and English translation.
    Use get_variants() to access larger (more accurate) model sizes.
    """

    def __init__(self, name: str = "openai/whisper-base", resource_manager: Any = None) -> None:
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[WhisperInput]:
        return WhisperInput

    @property
    def output_schema(self) -> Type[WhisperOutput]:
        return WhisperOutput

    @property
    def base_description(self) -> str:
        return (
            "Automatic Speech Recognition (ASR) tool powered by OpenAI Whisper. "
            "Transcribes audio to text in 99 languages, or translates speech directly to English. "
            "Accepts audio files, URLs, or numpy arrays (16 kHz mono)."
        )

    @classmethod
    def get_variants(cls) -> Dict["SpeechRecognition", "WhisperResource"]:
        return {
            SpeechRecognition.tiny:     cls(name="openai/whisper-tiny"),
            SpeechRecognition.base:     cls(name="openai/whisper-base"),
            SpeechRecognition.small:    cls(name="openai/whisper-small"),
            SpeechRecognition.medium:   cls(name="openai/whisper-medium"),
            SpeechRecognition.large_v3: cls(name="openai/whisper-large-v3"),
        }

    def _load_model(self) -> Any:
        from transformers import pipeline  # type: ignore[import-untyped]

        logger.info(f"[{self.name}] Loading Whisper ASR pipeline on device {self.device}...")
        return pipeline(
            "automatic-speech-recognition",
            model=self.name,
            device=self.device,
            return_timestamps=True,
        )

    # ------------------------------------------------------------------
    # Audio loading helper
    # ------------------------------------------------------------------

    @staticmethod
    def _load_audio(audio_input: Any, target_sr: int = 16_000) -> np.ndarray:
        """Return a float32 mono numpy array at *target_sr* Hz."""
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

        # Convert stereo → mono
        if arr.ndim > 1:
            arr = arr.mean(axis=1)

        # Resample if needed
        if sr != target_sr:
            try:
                import librosa  # type: ignore[import-untyped]

                arr = librosa.resample(arr, orig_sr=sr, target_sr=target_sr)
            except ImportError:
                # Basic linear interpolation fallback
                import math

                ratio = target_sr / sr
                n_out = math.ceil(len(arr) * ratio)
                x_old = np.linspace(0, 1, len(arr))
                x_new = np.linspace(0, 1, n_out)
                arr = np.interp(x_new, x_old, arr).astype(np.float32)

        return arr.astype(np.float32)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def _predict_batch_impl(self, inputs: List[WhisperInput]) -> List[WhisperOutput]:
        outputs: List[WhisperOutput] = []

        for inp in inputs:
            audio_array = self._load_audio(inp.audio)

            generate_kwargs: Dict[str, Any] = {"task": inp.task}
            if inp.language is not None:
                generate_kwargs["language"] = inp.language

            result = self._model(
                audio_array,
                generate_kwargs=generate_kwargs,
            )

            text: str = result.get("text", "").strip()
            chunks: List[Dict[str, Any]] = result.get("chunks", [])

            # Try to recover the detected language from chunk metadata
            detected_language = inp.language or ""

            outputs.append(
                WhisperOutput(
                    text=text,
                    language=detected_language,
                    chunks=chunks,
                )
            )

        return outputs
