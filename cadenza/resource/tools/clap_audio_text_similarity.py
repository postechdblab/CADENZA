"""CLAP audio-text cross-modal similarity resource.

Computes cosine similarity between an audio clip and a text query using CLAP.
Unlike fixed-label classification (OpAudioCls with 527 AudioSet classes), this
returns a continuous relevance score for any audio-text pair and supports
zero-shot classification with arbitrary candidate labels.

Model: laion/clap-htsat-fused
"""
import logging
from typing import Any, List, Type

import numpy as np
from pydantic import Field

from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import AudioTextSimilarity

logger = logging.getLogger(__name__)


class AudioTextSimInput(DictCompatibleModel):
    audio: Any = Field(
        ...,
        description=(
            "Audio input. Accepts: file path (str), URL (str), "
            "raw numpy array (float32, 48 kHz mono), or bytes."
        ),
    )
    query: str = Field(..., description="Text query to compare against the audio.")


class AudioTextSimOutput(DictCompatibleModel):
    score: float = Field(..., description="Similarity score (0.0–1.0).")


class CLAPAudioTextSimilarityResource(
    BaseResource[AudioTextSimInput, AudioTextSimOutput]
):
    """Audio-text cross-modal similarity using LAION CLAP.

    Returns a continuous similarity score between an audio clip and a text query.
    Useful for audio-text matching, cross-modal retrieval, and zero-shot audio
    classification with arbitrary labels.
    """

    task_spec = AudioTextSimilarity.default

    def __init__(
        self,
        name: str = "laion/clap-htsat-fused",
        resource_manager: Any = None,
    ) -> None:
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[AudioTextSimInput]:
        return AudioTextSimInput

    @property
    def output_schema(self) -> Type[AudioTextSimOutput]:
        return AudioTextSimOutput

    @property
    def base_description(self) -> str:
        return (
            "Audio-text cross-modal similarity using LAION CLAP. "
            "Returns a relevance score (0–1) between an audio clip and a text query. "
            "Useful for audio-text matching, cross-modal retrieval, and zero-shot "
            "audio classification."
        )

    def _load_model(self) -> Any:
        import torch
        from transformers import ClapModel, ClapProcessor

        logger.info("[%s] Loading CLAP for audio-text similarity...", self.name)
        processor = ClapProcessor.from_pretrained(self.name)
        model = ClapModel.from_pretrained(self.name)
        if self.device >= 0:
            model = model.to(torch.device(f"cuda:{self.device}"))
        return {"model": model, "processor": processor}

    @staticmethod
    def _load_audio(audio_input: Any, target_sr: int = 48_000) -> np.ndarray:
        """Load audio and return float32 mono numpy array at target_sr Hz.

        CLAP expects 48 kHz audio (resampled internally if needed, but
        providing correct sample rate avoids quality loss).
        """
        if isinstance(audio_input, np.ndarray):
            arr = audio_input.astype(np.float32)
            if arr.ndim > 1:
                arr = arr.mean(axis=0)
            return arr

        if isinstance(audio_input, bytes):
            import io
            import soundfile as sf

            arr, sr = sf.read(io.BytesIO(audio_input), dtype="float32")
        elif isinstance(audio_input, str) and (
            audio_input.startswith("http://") or audio_input.startswith("https://")
        ):
            import io

            import requests
            import soundfile as sf

            resp = requests.get(audio_input, timeout=30)
            resp.raise_for_status()
            arr, sr = sf.read(io.BytesIO(resp.content), dtype="float32")
        else:
            import soundfile as sf

            arr, sr = sf.read(audio_input, dtype="float32")

        if arr.ndim > 1:
            arr = arr.mean(axis=1)

        if sr != target_sr:
            try:
                import librosa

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
        self, inputs: List[AudioTextSimInput]
    ) -> List[AudioTextSimOutput]:
        import torch

        model = self._model["model"]
        processor = self._model["processor"]
        device = f"cuda:{self.device}" if self.device >= 0 else "cpu"

        outputs: List[AudioTextSimOutput] = []
        for inp in inputs:
            audio_array = self._load_audio(inp.audio)
            processed = processor(
                text=[inp.query],
                audio=[audio_array],
                return_tensors="pt",
                padding=True,
                sampling_rate=48_000,
            )
            processed = {k: v.to(device) for k, v in processed.items()}

            with torch.no_grad():
                result = model(**processed)

            score = result.logits_per_audio[0, 0].item()
            # CLAP logits are not bounded; apply sigmoid to get [0, 1]
            score = torch.sigmoid(torch.tensor(score)).item()
            outputs.append(AudioTextSimOutput(score=float(score)))

        return outputs
