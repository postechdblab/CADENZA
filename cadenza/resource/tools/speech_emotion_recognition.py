"""Speech emotion recognition resource.

Wav2Vec2-based model fine-tuned on RAVDESS for recognising emotion from
raw audio.  Complements text-based emotion models (distilroberta_emotion_english,
go_emotions) by working directly on spoken audio signals.

Detects 8 emotions: angry, calm, disgust, fearful, happy, neutral, sad, surprised.

Model: ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition
"""
import logging
from typing import Any, List, Type

from pydantic import Field

from cadenza.resource.base_resource import BaseResource, DictCompatibleModel
from cadenza.resource.tasks import SpeechEmotion

logger = logging.getLogger(__name__)

_EMOTIONS = ["angry", "calm", "disgust", "fearful", "happy", "neutral", "sad", "surprised"]


class SpeechEmotionInput(DictCompatibleModel):
    audio: Any = Field(
        ...,
        description=(
            "Audio input. Accepts: file path (str), URL (str), numpy array (float32, "
            "16 kHz mono), or a dict with keys 'array' (numpy) and 'sampling_rate' (int)."
        ),
    )


class EmotionScore(DictCompatibleModel):
    emotion: str = Field(..., description="Emotion label.")
    score: float = Field(..., description="Confidence score (0.0–1.0).")


class SpeechEmotionOutput(DictCompatibleModel):
    emotion: str = Field(..., description="Top-1 predicted emotion.")
    score: float = Field(..., description="Top-1 confidence score.")
    all_scores: List[EmotionScore] = Field(
        ...,
        description="Scores for all emotion classes, sorted by score descending.",
    )


class SpeechEmotionRecognitionResource(BaseResource[SpeechEmotionInput, SpeechEmotionOutput]):
    """Speech emotion recognition from audio using Wav2Vec2 (RAVDESS).

    Detects 8 emotions (angry, calm, disgust, fearful, happy, neutral, sad, surprised)
    from raw audio.  Complements text-based emotion models for voice/call analysis.
    Input audio should be 16 kHz mono; other sample rates are resampled automatically.
    """

    task_spec = SpeechEmotion.default

    def __init__(
        self,
        name: str = "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition",
        resource_manager: Any = None,
    ) -> None:
        super().__init__(name, resource_manager)

    @property
    def input_schema(self) -> Type[SpeechEmotionInput]:
        return SpeechEmotionInput

    @property
    def output_schema(self) -> Type[SpeechEmotionOutput]:
        return SpeechEmotionOutput

    @property
    def base_description(self) -> str:
        return (
            "Speech emotion recognition from audio (Wav2Vec2, RAVDESS 8 emotions). "
            "Classifies spoken audio into: angry, calm, disgust, fearful, happy, "
            "neutral, sad, or surprised. Works on 16 kHz mono audio (file path, URL, "
            "or numpy array). Useful for call analytics, voice UX, and affective computing."
        )

    def _load_model(self) -> Any:
        from transformers import pipeline

        device = self.device if self.device >= 0 else -1
        logger.info(f"[{self.name}] Loading speech emotion recognition pipeline on device {device}...")
        return pipeline(
            "audio-classification",
            model=self.name,
            device=device,
        )

    def _predict_batch_impl(
        self, inputs: List[SpeechEmotionInput]
    ) -> List[SpeechEmotionOutput]:
        outputs: List[SpeechEmotionOutput] = []

        for inp in inputs:
            results = self._model(inp.audio, top_k=len(_EMOTIONS))

            # Normalise to list if single-item dict returned
            if isinstance(results, dict):
                results = [results]

            all_scores = [
                EmotionScore(emotion=r["label"].lower(), score=float(r["score"]))
                for r in results
            ]
            all_scores.sort(key=lambda x: x.score, reverse=True)

            outputs.append(
                SpeechEmotionOutput(
                    emotion=all_scores[0].emotion,
                    score=all_scores[0].score,
                    all_scores=all_scores,
                )
            )

        return outputs
