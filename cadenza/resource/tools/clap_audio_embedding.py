"""CLAP audio embedding resource.

Embeds audio clips into 512-dimensional vectors using CLAP's audio encoder.
These vectors live in the same embedding space as CLAP text embeddings,
enabling cross-modal retrieval and similarity search.

Model: laion/clap-htsat-fused
"""
import logging
from typing import Any, List, Type

import numpy as np
from pydantic import Field

from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import AudioEmbedding

logger = logging.getLogger(__name__)


class CLAPAudioEmbeddingInput(DictCompatibleModel):
    audio: Any = Field(
        ...,
        description=(
            "Audio input. Accepts: file path (str), URL (str), "
            "raw numpy array (float32, 48 kHz mono), or bytes."
        ),
    )


class CLAPAudioEmbeddingOutput(DictCompatibleModel):
    embedding: List[float] = Field(..., description="512-dim audio embedding vector.")
    dimension: int = Field(..., description="Embedding dimension.")


class CLAPAudioEmbeddingResource(
    BaseResource[CLAPAudioEmbeddingInput, CLAPAudioEmbeddingOutput]
):
    """Audio embedding using LAION CLAP audio encoder.

    Produces 512-dimensional vectors in a joint audio-text embedding space.
    Useful for audio similarity search, clustering, and cross-modal retrieval.
    """

    task_spec = AudioEmbedding.clap

    def __init__(
        self,
        name: str = "laion/clap-htsat-fused",
        resource_manager: Any = None,
    ) -> None:
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[CLAPAudioEmbeddingInput]:
        return CLAPAudioEmbeddingInput

    @property
    def output_schema(self) -> Type[CLAPAudioEmbeddingOutput]:
        return CLAPAudioEmbeddingOutput

    @property
    def base_description(self) -> str:
        return (
            "Audio embedding using LAION CLAP audio encoder. "
            "Produces 512-dim vectors in a joint audio-text embedding space. "
            "Useful for audio similarity search, clustering, and cross-modal retrieval."
        )

    def _load_model(self) -> Any:
        import torch
        from transformers import ClapModel, ClapProcessor

        logger.info("[%s] Loading CLAP for audio embedding...", self.name)
        processor = ClapProcessor.from_pretrained(self.name)
        model = ClapModel.from_pretrained(self.name)
        if self.device >= 0:
            model = model.to(torch.device(f"cuda:{self.device}"))
        return {"model": model, "processor": processor}

    @staticmethod
    def _load_audio(audio_input: Any, target_sr: int = 48_000) -> np.ndarray:
        """Load audio and return float32 mono numpy array at target_sr Hz."""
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
        self, inputs: List[CLAPAudioEmbeddingInput]
    ) -> List[CLAPAudioEmbeddingOutput]:
        import torch

        model = self._model["model"]
        processor = self._model["processor"]
        device = f"cuda:{self.device}" if self.device >= 0 else "cpu"

        outputs: List[CLAPAudioEmbeddingOutput] = []
        for inp in inputs:
            audio_array = self._load_audio(inp.audio)
            processed = processor(
                audio=[audio_array],
                return_tensors="pt",
                sampling_rate=48_000,
            )
            processed = {k: v.to(device) for k, v in processed.items()}

            with torch.no_grad():
                audio_features = model.get_audio_features(**processed)

            # L2 normalize
            audio_features = audio_features / audio_features.norm(dim=-1, keepdim=True)
            embedding = audio_features[0].cpu().tolist()

            outputs.append(CLAPAudioEmbeddingOutput(
                embedding=embedding,
                dimension=len(embedding),
            ))

        return outputs
