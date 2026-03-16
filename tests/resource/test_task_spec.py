"""Tests for the TaskSpec-based resource access system (3-level: category/task/variant).

Verifies:
  - TaskSpec string representation (3-field)
  - assign() + get() with TaskSpec objects
  - Auto-assignment to TaskSpec keys on registry bridging
  - Fallback chain with TaskSpec
  - resource/__init__.py exports all category classes
  - Method chaining with assign()
"""
from __future__ import annotations

import pytest

import cadenza.resource.resource_manager as rm_mod
from cadenza.adapters.types import EmbedResult, GenerateResult, Usage
from cadenza.resource.bridges import EmbeddingAdapterResource, LLMAdapterResource
from cadenza.resource.resource_manager import ResourceManager, set_resource_manager
from cadenza.resource.tasks import (
    AudioClassification,
    DepthEstimation,
    DocumentQA,
    GrammarCorrection,
    ImageCaptioning,
    ImageClassification,
    ImageEditing,
    ImageSegmentation,
    OCR,
    ObjectDetection,
    QuestionAnswering,
    Summarization,
    TableQA,
    TaskSpec,
    TextClassification,
    TextEmbedding,
    TextGeneration,
    TextRanking,
    TokenClassification,
    Translation,
    VisionLanguage,
    VisualQA,
    ZeroShotImageClassification,
    ZeroShotObjectDetection,
)


# ---------------------------------------------------------------------------
# Inline adapter stubs
# ---------------------------------------------------------------------------


class EchoLLMAdapter:
    model = "echo-llm"
    max_batch_size = 4

    def generate(self, batch, **kwargs):
        outputs = [msgs[-1].content for msgs in batch]
        u = Usage(
            prompt_tokens=5, completion_tokens=3, total_tokens=8,
            cost=0.002, requests=len(batch),
        )
        return GenerateResult(outputs=outputs, usage=u, model=self.model)


class EchoLLMAdapterB:
    model = "echo-llm-strong"
    max_batch_size = 4

    def generate(self, batch, **kwargs):
        outputs = [f"strong:{msgs[-1].content}" for msgs in batch]
        u = Usage(
            prompt_tokens=5, completion_tokens=3, total_tokens=8,
            cost=0.01, requests=len(batch),
        )
        return GenerateResult(outputs=outputs, usage=u, model=self.model)


class EchoEmbAdapter:
    model = "echo-emb"
    max_batch_size = 4

    def embed(self, texts, **kwargs):
        embs = [[1.0] for _ in texts]
        u = Usage(prompt_tokens=len(texts), total_tokens=len(texts), cost=0.001, requests=1)
        return EmbedResult(embeddings=embs, usage=u, model=self.model)


class MockRegistry:
    def __init__(self, llms=None, embs=None):
        self._llms = llms or {}
        self._embs = embs or {}

    def llm_names(self):
        return list(self._llms)

    def embedding_names(self):
        return list(self._embs)

    def get_llm(self, name):
        return self._llms[name]

    def get_embedding(self, name):
        return self._embs[name]


# ---------------------------------------------------------------------------
# TestTaskSpecRepresentation
# ---------------------------------------------------------------------------


class TestTaskSpecRepresentation:
    def test_str_format_three_parts(self):
        assert str(TextGeneration.default) == "text-generation/general/default"
        assert str(TokenClassification.NER.default) == "token-classification/ner/default"
        assert str(ObjectDetection.General.nano) == "object-detection/general/nano"

    def test_repr_contains_all_fields(self):
        r = repr(TextGeneration.default)
        assert "text-generation" in r
        assert "general" in r
        assert "default" in r

    def test_frozen_equality(self):
        a = TaskSpec("text-generation", "general", "default")
        b = TaskSpec("text-generation", "general", "default")
        assert a == b

    def test_frozen_inequality(self):
        a = TaskSpec("text-generation", "general", "default")
        b = TaskSpec("text-generation", "general", "strong")
        assert a != b

    def test_simple_category_produces_taskspec(self):
        for attr in ["default", "strong", "fast"]:
            spec = getattr(TextGeneration, attr)
            assert isinstance(spec, TaskSpec)

    def test_nested_category_produces_taskspec(self):
        assert isinstance(TokenClassification.NER.default, TaskSpec)
        assert isinstance(TokenClassification.NER.multilingual, TaskSpec)
        assert isinstance(TokenClassification.Coref.default, TaskSpec)
        assert isinstance(TextClassification.NLI.default, TaskSpec)
        assert isinstance(TextClassification.Sentiment.multilingual, TaskSpec)
        assert isinstance(ObjectDetection.General.nano, TaskSpec)
        assert isinstance(ObjectDetection.Pose.nano, TaskSpec)
        assert isinstance(OCR.Printed.base, TaskSpec)
        assert isinstance(OCR.Handwritten.default, TaskSpec)
        assert isinstance(TextRanking.Reranking.default, TaskSpec)
        assert isinstance(TextRanking.STS.default, TaskSpec)

    def test_all_nlp_categories_have_taskspecs(self):
        def _has_taskspec(cls) -> bool:
            """Recursively checks if a class or its nested classes contain a TaskSpec."""
            for v in vars(cls).values():
                if isinstance(v, TaskSpec):
                    return True
                if isinstance(v, type) and _has_taskspec(v):
                    return True
            return False

        categories = [
            TextGeneration, TextEmbedding, TokenClassification,
            TextClassification, Translation, Summarization, TextRanking,
            GrammarCorrection, QuestionAnswering, TableQA,
        ]
        for cls in categories:
            assert _has_taskspec(cls), f"{cls.__name__} has no TaskSpec members"

    def test_all_vision_categories_have_taskspecs(self):
        def _has_taskspec(cls) -> bool:
            for v in vars(cls).values():
                if isinstance(v, TaskSpec):
                    return True
                if isinstance(v, type) and _has_taskspec(v):
                    return True
            return False

        categories = [
            VisionLanguage, ImageCaptioning, VisualQA, ObjectDetection,
            ZeroShotObjectDetection, ImageSegmentation, ImageClassification,
            OCR, ImageEditing, ZeroShotImageClassification, DepthEstimation,
            DocumentQA,
        ]
        for cls in categories:
            assert _has_taskspec(cls), f"{cls.__name__} has no TaskSpec members"

    def test_all_audio_categories_have_taskspecs(self):
        assert isinstance(AudioClassification.default, TaskSpec)


# ---------------------------------------------------------------------------
# TestAssign
# ---------------------------------------------------------------------------


class TestAssign:
    def _rm_with_llm(self) -> ResourceManager:
        reg = MockRegistry(llms={"my-llm": EchoLLMAdapter()})
        return ResourceManager(registry=reg, auto_discover=False)

    def test_assign_and_get(self):
        rm = self._rm_with_llm()
        rm.assign(TextGeneration.strong, "my-llm")
        resource = rm.get(TextGeneration.strong)
        assert isinstance(resource, LLMAdapterResource)

    def test_assign_is_chainable(self):
        reg = MockRegistry(llms={"llm-a": EchoLLMAdapter(), "llm-b": EchoLLMAdapterB()})
        rm = ResourceManager(registry=reg, auto_discover=False)
        result = (
            rm.assign(TextGeneration.default, "llm-a")
              .assign(TextGeneration.strong, "llm-b")
        )
        assert result is rm

    def test_assign_override(self):
        reg = MockRegistry(llms={"llm-a": EchoLLMAdapter(), "llm-b": EchoLLMAdapterB()})
        rm = ResourceManager(registry=reg, auto_discover=False)
        rm.assign(TextGeneration.default, "llm-a")
        rm.assign(TextGeneration.default, "llm-b")
        resource = rm.get(TextGeneration.default)
        assert resource._adapter.model == "echo-llm-strong"

    def test_assign_to_unknown_resource_raises(self):
        rm = ResourceManager(auto_discover=False)
        with pytest.raises(KeyError, match="not registered"):
            rm.assign(TextGeneration.default, "nonexistent")

    def test_get_by_taskspec_and_by_string_key(self):
        reg = MockRegistry(llms={"my-llm": EchoLLMAdapter()})
        rm = ResourceManager(registry=reg, auto_discover=False)
        rm.assign(TextGeneration.strong, "my-llm")
        by_spec = rm.get(TextGeneration.strong)
        by_key = rm.get("text-generation/general/strong")
        assert by_spec is by_key


# ---------------------------------------------------------------------------
# TestTaskSpecFallbackChain
# ---------------------------------------------------------------------------


class TestTaskSpecFallbackChain:
    def _rm_with_default(self) -> ResourceManager:
        reg = MockRegistry(llms={"my-llm": EchoLLMAdapter()})
        rm = ResourceManager(registry=reg, auto_discover=False)
        rm.assign(TextGeneration.default, "my-llm")
        return rm

    def test_fast_falls_back_to_default(self):
        rm = self._rm_with_default()
        assert rm.get(TextGeneration.fast) is rm.get(TextGeneration.default)

    def test_strong_falls_back_to_default(self):
        rm = self._rm_with_default()
        assert rm.get(TextGeneration.strong) is rm.get(TextGeneration.default)

    def test_vision_falls_back_to_default(self):
        rm = self._rm_with_default()
        assert rm.get(VisionLanguage.default) is rm.get(TextGeneration.default)

    def test_strong_does_not_fall_back_to_fast(self):
        rm = ResourceManager(auto_discover=False)
        rm.register(LLMAdapterResource(EchoLLMAdapter()), tool_name="llm-a")
        rm.assign(TextGeneration.fast, "llm-a")
        with pytest.raises(KeyError):
            rm.get(TextGeneration.strong)

    def test_fallback_chain_exhausted_raises_key_error(self):
        rm = ResourceManager(auto_discover=False)
        with pytest.raises(KeyError):
            rm.get(TextGeneration.fast)

    def test_explicit_assignment_takes_priority_over_fallback(self):
        reg = MockRegistry(llms={"llm-a": EchoLLMAdapter(), "llm-b": EchoLLMAdapterB()})
        rm = ResourceManager(registry=reg, auto_discover=False)
        rm.assign(TextGeneration.default, "llm-a")
        rm.assign(TextGeneration.fast, "llm-b")
        assert rm.get(TextGeneration.fast) is not rm.get(TextGeneration.default)

    def test_unregistered_taskspec_raises_key_error(self):
        rm = self._rm_with_default()
        with pytest.raises(KeyError):
            rm.get(TextEmbedding.default)


# ---------------------------------------------------------------------------
# TestTaskSpecAutoAssignment
# ---------------------------------------------------------------------------


class TestTaskSpecAutoAssignment:
    def test_first_llm_auto_assigned_as_text_generation_default(self):
        reg = MockRegistry(llms={"my-llm": EchoLLMAdapter()})
        rm = ResourceManager(registry=reg, auto_discover=False)
        assert isinstance(rm.get(TextGeneration.default), LLMAdapterResource)

    def test_first_embedding_auto_assigned_as_text_embedding_default(self):
        reg = MockRegistry(embs={"my-emb": EchoEmbAdapter()})
        rm = ResourceManager(registry=reg, auto_discover=False)
        assert isinstance(rm.get(TextEmbedding.default), EmbeddingAdapterResource)

    def test_no_llm_registered_raises(self):
        rm = ResourceManager(auto_discover=False)
        with pytest.raises(KeyError):
            rm.get(TextGeneration.default)

    def test_multiple_llms_first_becomes_default(self):
        reg = MockRegistry(llms={"llm-first": EchoLLMAdapter(), "llm-second": EchoLLMAdapterB()})
        rm = ResourceManager(registry=reg, auto_discover=False)
        assert rm.get(TextGeneration.default) is rm.get("llm-first")

    def test_explicit_assign_overrides_auto_assignment(self):
        reg = MockRegistry(llms={"llm-a": EchoLLMAdapter(), "llm-b": EchoLLMAdapterB()})
        rm = ResourceManager(registry=reg, auto_discover=False)
        rm.assign(TextGeneration.default, "llm-b")
        assert rm.get(TextGeneration.default)._adapter.model == "echo-llm-strong"

    def test_exact_name_and_taskspec_coexist(self):
        reg = MockRegistry(llms={"my-llm": EchoLLMAdapter()})
        rm = ResourceManager(registry=reg, auto_discover=False)
        assert rm.get("my-llm") is rm.get(TextGeneration.default)


# ---------------------------------------------------------------------------
# TestResourceInitExports
# ---------------------------------------------------------------------------


class TestResourceInitExports:
    def test_taskspec_exported(self):
        import cadenza.resource as res
        assert hasattr(res, "TaskSpec")
        assert res.TaskSpec is TaskSpec

    def test_all_category_classes_exported(self):
        import cadenza.resource as res
        expected = [
            "TextGeneration", "TextEmbedding", "TokenClassification",
            "TextClassification", "Translation", "Summarization", "TextRanking",
            "GrammarCorrection", "QuestionAnswering", "TableQA",
            "VisionLanguage", "ImageCaptioning", "VisualQA", "ObjectDetection",
            "ZeroShotObjectDetection", "ImageSegmentation", "ImageClassification",
            "OCR", "ImageEditing", "ZeroShotImageClassification", "DepthEstimation",
            "DocumentQA", "SpeechRecognition", "AudioClassification",
        ]
        for name in expected:
            assert hasattr(res, name), f"cadenza.resource missing export: {name}"

    def test_text2text_not_exported(self):
        import cadenza.resource as res
        assert not hasattr(res, "Text2Text")

    def test_grammar_correction_exported(self):
        import cadenza.resource as res
        assert hasattr(res, "GrammarCorrection")


# ---------------------------------------------------------------------------
# TestSetResourceManagerTaskSpec
# ---------------------------------------------------------------------------


class TestSetResourceManagerTaskSpec:
    def setup_method(self):
        rm_mod.CADENZA_RESOURCE_MANAGER = None

    def teardown_method(self):
        rm_mod.CADENZA_RESOURCE_MANAGER = None

    def test_set_then_get_text_generation_default(self):
        reg = MockRegistry(llms={"my-llm": EchoLLMAdapter()})
        rm = ResourceManager(registry=reg, auto_discover=False)
        set_resource_manager(rm)
        from cadenza.resource.resource_manager import CADENZA_RESOURCE_MANAGER as RM
        assert isinstance(RM.get(TextGeneration.default), LLMAdapterResource)

    def test_set_with_explicit_taskspec_assignments(self):
        reg = MockRegistry(
            llms={"mini": EchoLLMAdapter(), "large": EchoLLMAdapterB()},
            embs={"emb": EchoEmbAdapter()},
        )
        rm = ResourceManager(registry=reg, auto_discover=False)
        rm.assign(TextGeneration.default, "mini") \
          .assign(TextGeneration.strong, "large") \
          .assign(TextEmbedding.default, "emb")
        set_resource_manager(rm)
        from cadenza.resource.resource_manager import CADENZA_RESOURCE_MANAGER as RM

        assert isinstance(RM.get(TextGeneration.strong), LLMAdapterResource)
        assert isinstance(RM.get(TextEmbedding.default), EmbeddingAdapterResource)
        assert RM.get(TextGeneration.fast) is RM.get(TextGeneration.default)


# ---------------------------------------------------------------------------
# New TaskSpec entries (resource additions 2026-03-03)
# ---------------------------------------------------------------------------


class TestNewTaskSpecs:
    """Verify all TaskSpec entries added alongside the new resource files."""

    def test_new_top_level_classes_importable(self):
        from cadenza.resource.tasks import (
            EventExtraction,
            FaceEmotion,
            RelationExtraction,
            SpeechEmotion,
        )
        assert RelationExtraction.default is not None
        assert EventExtraction.default is not None
        assert SpeechEmotion.default is not None
        assert FaceEmotion.default is not None

    def test_new_variants_on_existing_classes(self):
        from cadenza.resource.tasks import (
            GrammarCorrection,
            ImageCaptioning,
            ImageSegmentation,
            OCR,
            ObjectDetection,
            QuestionAnswering,
            TextClassification,
            TextEmbedding,
            TextRanking,
            VisualQA,
            ZeroShotImageClassification,
        )
        assert TextEmbedding.bge_m3 is not None
        assert TextRanking.Reranking.multilingual is not None
        assert TextClassification.LanguageDetection.multilingual is not None
        assert ZeroShotImageClassification.siglip is not None
        assert ImageCaptioning.strong is not None
        assert VisualQA.strong is not None
        assert GrammarCorrection.large is not None
        assert QuestionAnswering.tiny is not None
        assert ObjectDetection.General.v11_nano is not None
        assert ObjectDetection.General.v11_small is not None
        assert ObjectDetection.General.v11_medium is not None
        assert ImageSegmentation.semantic is not None
        assert OCR.Document.default is not None

    def test_new_specs_string_format(self):
        from cadenza.resource.tasks import FaceEmotion, RelationExtraction, SpeechEmotion

        assert str(RelationExtraction.default) == "token-classification/relation-extraction/default"
        assert str(SpeechEmotion.default) == "audio-classification/speech-emotion/default"
        assert str(FaceEmotion.default) == "image-classification/face-emotion/default"

    def test_new_specs_are_frozen(self):
        from cadenza.resource.tasks import RelationExtraction

        with pytest.raises((AttributeError, TypeError)):
            RelationExtraction.default.category = "changed"  # type: ignore[misc]

    def test_new_specs_are_distinct_from_existing(self):
        from cadenza.resource.tasks import (
            ImageCaptioning,
            TextClassification,
            TextEmbedding,
        )

        assert TextEmbedding.bge_m3 != TextEmbedding.multilingual
        assert (
            TextClassification.LanguageDetection.multilingual
            != TextClassification.LanguageDetection.default
        )
        assert ImageCaptioning.strong != ImageCaptioning.default
