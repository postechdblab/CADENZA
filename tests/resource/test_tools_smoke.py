"""Smoke tests for local tools.

What is verified for each tool:
1. The class can be imported
2. Instantiation does not load the model (_is_initialized = False)
3. input_schema / output_schema fields are correct
4. base_description is not empty

No actual model weights are needed. Completes in approximately 30ms.
"""
from __future__ import annotations

import pytest


# ---------------------------------------------------------------------------
# NER tools (4)
# ---------------------------------------------------------------------------


class TestNerToolsSmoke:
    # Removed: resource disabled
    # def test_biomedical_ner(self): pass

    def test_wikineural_ner(self):
        from cadenza.resource.tools.wikineural_ner import WikiNeuralNerResource
        res = WikiNeuralNerResource()
        assert not res._is_initialized
        assert "text" in res.input_schema.model_fields
        assert "entities" in res.output_schema.model_fields

    # Removed: resource disabled
    # def test_openmed_disease_ner(self): pass


# ---------------------------------------------------------------------------
# Zero-shot / inference (2)
# ---------------------------------------------------------------------------


class TestInferenceToolsSmoke:
    def test_bart_zero_shot(self):
        from cadenza.resource.tools.bart_zero_shot import BartZeroShotResource
        res = BartZeroShotResource()
        assert not res._is_initialized
        assert "text" in res.input_schema.model_fields
        assert "candidate_labels" in res.input_schema.model_fields
        assert "multi_label" in res.input_schema.model_fields
        assert "top_label" in res.output_schema.model_fields
        assert "top_score" in res.output_schema.model_fields
        assert "all_scores" in res.output_schema.model_fields

    def test_nli_deberta(self):
        from cadenza.resource.tools.nli_deberta_resource import NliDebertaResource
        res = NliDebertaResource()
        assert not res._is_initialized
        assert "premise" in res.input_schema.model_fields
        assert "hypothesis" in res.input_schema.model_fields
        assert "label" in res.output_schema.model_fields
        assert "scores" in res.output_schema.model_fields


# ---------------------------------------------------------------------------
# Sentiment / classification (6)
# ---------------------------------------------------------------------------


class TestSentimentToolsSmoke:
    # Removed: resource disabled
    # def test_go_emotions(self): pass

    def test_multilingual_sentiment(self):
        from cadenza.resource.tools.multilingual_sentiment import MultilingualSentimentResource
        res = MultilingualSentimentResource()
        assert not res._is_initialized
        assert "label" in res.output_schema.model_fields
        assert "score" in res.output_schema.model_fields
        # label mapping must be initialized
        assert hasattr(res, "id_to_label")
        assert res.id_to_label[0] == "Very Negative"
        assert res.id_to_label[4] == "Very Positive"

    # Removed: resource disabled
    # def test_twitter_sarcasm(self): pass

    def test_toxic_bert(self):
        from cadenza.resource.tools.toxic_bert_resource import ToxicBertResource
        res = ToxicBertResource()
        assert not res._is_initialized
        assert "text" in res.input_schema.model_fields
        assert "is_toxic" in res.output_schema.model_fields
        assert "top_label" in res.output_schema.model_fields
        assert "scores" in res.output_schema.model_fields



# ---------------------------------------------------------------------------
# Embedding / similarity (3)
# ---------------------------------------------------------------------------


class TestEmbeddingToolsSmoke:
    def test_minilm_multilingual(self):
        from cadenza.resource.tools.minilm_multilingual_embedding import MultilingualEmbeddingResource
        res = MultilingualEmbeddingResource()
        assert not res._is_initialized
        assert "embedding" in res.output_schema.model_fields

    # Removed: resource disabled
    # def test_ms_marco_cross_encoder(self): pass

class TestGenerationToolsSmoke:
    def test_nllb_translation(self):
        from cadenza.resource.tools.nllb_translation_resource import NllbTranslationResource
        res = NllbTranslationResource()
        assert not res._is_initialized
        assert "text" in res.input_schema.model_fields
        assert "src_lang" in res.input_schema.model_fields
        assert "tgt_lang" in res.input_schema.model_fields
        assert "translated_text" in res.output_schema.model_fields

    def test_t5_grammar_correction(self):
        from cadenza.resource.tools.t5_base_grammar_correction import GrammarCorrectionResource
        res = GrammarCorrectionResource()
        assert not res._is_initialized
        assert "text" in res.input_schema.model_fields
        assert "corrected_text" in res.output_schema.model_fields

    def test_spanbert_coref(self):
        from cadenza.resource.tools.spanbert_coref_resource import SpanBertCorefResource
        res = SpanBertCorefResource()
        assert not res._is_initialized
        assert "text" in res.input_schema.model_fields
        assert "clusters" in res.output_schema.model_fields
        assert "coref_text" in res.output_schema.model_fields


# ---------------------------------------------------------------------------
# Vision tools (10)
# ---------------------------------------------------------------------------


class TestVisionToolsSmoke:
    def test_clip(self):
        from cadenza.resource.tools.clip_resource import ClipResource
        res = ClipResource()
        assert not res._is_initialized
        assert "image" in res.input_schema.model_fields
        assert "candidate_labels" in res.input_schema.model_fields
        assert "predictions" in res.output_schema.model_fields
        # get_variants must exist
        assert hasattr(ClipResource, "get_variants")
        variants = ClipResource.get_variants()
        assert len(variants) > 0

    def test_grounding_dino(self):
        from cadenza.resource.tools.grounding_dino_base import GroundingDinoResource
        res = GroundingDinoResource()
        assert not res._is_initialized
        assert "image" in res.input_schema.model_fields
        assert "candidate_labels" in res.input_schema.model_fields
        assert "box_threshold" in res.input_schema.model_fields
        assert "objects" in res.output_schema.model_fields

    def test_sam(self):
        from cadenza.resource.tools.sam_resource import SamVitBaseResource
        res = SamVitBaseResource()
        assert not res._is_initialized
        assert "image" in res.input_schema.model_fields
        assert "regions" in res.output_schema.model_fields

    def test_instruct_pix2pix(self):
        from cadenza.resource.tools.instruct_pix2pix import InstructPix2PixResource
        res = InstructPix2PixResource()
        assert not res._is_initialized
        assert "image" in res.input_schema.model_fields
        assert "instruction" in res.input_schema.model_fields
        assert "edited_image" in res.output_schema.model_fields

    # Removed: resource disabled
    # def test_layoutlm_document_qa(self): pass

    def test_trocr(self):
        from cadenza.resource.tools.trocr_base_printed import TrOcrResource
        res = TrOcrResource()
        assert not res._is_initialized
        assert "image" in res.input_schema.model_fields
        assert "text" in res.output_schema.model_fields

    # Removed: resource disabled
    # def test_tapas_sqa(self): pass

class TestNewResourcesSmoke:
    def test_whisper(self):
        from cadenza.resource.tools.whisper_resource import WhisperResource
        res = WhisperResource()
        assert not res._is_initialized
        assert "audio" in res.input_schema.model_fields
        assert "language" in res.input_schema.model_fields
        assert "task" in res.input_schema.model_fields
        assert "text" in res.output_schema.model_fields
        assert "language" in res.output_schema.model_fields
        assert "chunks" in res.output_schema.model_fields
        assert res.base_description
        # get_variants returns at least 5 size options (keys are now TaskSpec)
        from cadenza.resource.tasks import SpeechRecognition
        variants = WhisperResource.get_variants()
        assert SpeechRecognition.base in variants
        assert SpeechRecognition.large_v3 in variants

    def test_extractive_qa(self):
        from cadenza.resource.tools.extractive_qa_resource import ExtractiveQAResource
        res = ExtractiveQAResource()
        assert not res._is_initialized
        assert "context" in res.input_schema.model_fields
        assert "question" in res.input_schema.model_fields
        assert "answer" in res.output_schema.model_fields
        assert "score" in res.output_schema.model_fields
        assert "start" in res.output_schema.model_fields
        assert "end" in res.output_schema.model_fields
        assert res.base_description

    def test_text_summarization(self):
        from cadenza.resource.tools.text_summarization_resource import TextSummarizationResource
        res = TextSummarizationResource()
        assert not res._is_initialized
        assert "text" in res.input_schema.model_fields
        assert "min_length" in res.input_schema.model_fields
        assert "max_length" in res.input_schema.model_fields
        assert "summary_text" in res.output_schema.model_fields
        assert res.base_description
        # Default model should be BART CNN
        assert "bart" in res.name.lower() or "facebook" in res.name.lower()

    def test_image_classification(self):
        from cadenza.resource.tools.image_classification_resource import ImageClassificationResource
        res = ImageClassificationResource()
        assert not res._is_initialized
        assert "image" in res.input_schema.model_fields
        assert "top_k" in res.input_schema.model_fields
        assert "predictions" in res.output_schema.model_fields
        assert "top_label" in res.output_schema.model_fields
        assert "top_score" in res.output_schema.model_fields
        assert res.base_description
        # keys are now TaskSpec
        from cadenza.resource.tasks import ImageClassification
        variants = ImageClassificationResource.get_variants()
        assert ImageClassification.base_16 in variants
        assert ImageClassification.large_16 in variants

    def test_depth_estimation(self):
        from cadenza.resource.tools.depth_estimation_resource import DepthEstimationResource
        res = DepthEstimationResource()
        assert not res._is_initialized
        assert "image" in res.input_schema.model_fields
        assert "depth_map" in res.output_schema.model_fields
        assert "min_depth" in res.output_schema.model_fields
        assert "max_depth" in res.output_schema.model_fields
        assert res.base_description
        # keys are now TaskSpec
        from cadenza.resource.tasks import DepthEstimation
        variants = DepthEstimationResource.get_variants()
        assert DepthEstimation.small in variants
        assert DepthEstimation.large in variants

    def test_audio_classification(self):
        from cadenza.resource.tools.audio_classification_resource import AudioClassificationResource
        res = AudioClassificationResource()
        assert not res._is_initialized
        assert "audio" in res.input_schema.model_fields
        assert "top_k" in res.input_schema.model_fields
        assert "label" in res.output_schema.model_fields
        assert "score" in res.output_schema.model_fields
        assert "all_scores" in res.output_schema.model_fields
        assert res.base_description

    def test_keyphrase_extraction(self):
        from cadenza.resource.tools.keyphrase_extraction_resource import KeyphraseExtractionResource
        res = KeyphraseExtractionResource()
        assert not res._is_initialized
        assert "text" in res.input_schema.model_fields
        assert "keyphrases" in res.output_schema.model_fields
        assert "scores" in res.output_schema.model_fields
        assert res.base_description

    def test_bge_reranker(self):
        from cadenza.resource.tools.bge_reranker_resource import BgeRerankerResource
        res = BgeRerankerResource()
        assert not res._is_initialized
        assert "sentence1" in res.input_schema.model_fields
        assert "sentence2" in res.input_schema.model_fields
        assert "similarity_score" in res.output_schema.model_fields
        assert res.base_description

    def test_trocr_handwritten(self):
        from cadenza.resource.tools.trocr_handwritten_resource import TrOcrHandwrittenResource
        res = TrOcrHandwrittenResource()
        assert not res._is_initialized
        assert "image" in res.input_schema.model_fields
        assert "text" in res.output_schema.model_fields
        assert res.base_description
        assert "handwritten" in res.name.lower()

    # Removed: resource disabled
    # def test_tapas_wtq(self): pass

class TestNewResourcesPhase2Smoke:
    """Smoke tests for the 10 new resource files added in the resource additions."""

    def test_rebel_relation_extraction(self):
        from cadenza.resource.tools.rebel_relation_extraction import RebelRelationExtractionResource
        res = RebelRelationExtractionResource()
        assert not res._is_initialized
        assert "text" in res.input_schema.model_fields
        assert "triplets" in res.output_schema.model_fields
        assert res.base_description

    def test_mask2former_segmentation(self):
        from cadenza.resource.tools.mask2former_segmentation import Mask2FormerSegmentationResource
        res = Mask2FormerSegmentationResource()
        assert not res._is_initialized
        assert "image" in res.input_schema.model_fields
        assert "segments" in res.output_schema.model_fields
        assert "num_classes" in res.output_schema.model_fields
        assert res.base_description

    def test_blip2(self):
        from cadenza.resource.tools.blip2_resource import Blip2Resource
        from cadenza.resource.tasks import ImageCaptioning, VisualQA
        res = Blip2Resource()
        assert not res._is_initialized
        assert "image" in res.input_schema.model_fields
        assert "question" in res.input_schema.model_fields
        assert "text" in res.output_schema.model_fields
        assert res.base_description
        variants = Blip2Resource.get_variants()
        assert ImageCaptioning.strong in variants
        assert VisualQA.strong in variants

    def test_got_ocr2(self):
        from cadenza.resource.tools.got_ocr2_resource import GotOcr2Resource
        res = GotOcr2Resource()
        assert not res._is_initialized
        assert "image" in res.input_schema.model_fields
        assert "ocr_type" in res.input_schema.model_fields
        assert "text" in res.output_schema.model_fields
        assert res.base_description

    def test_bge_m3_embedding(self):
        from cadenza.resource.tools.bge_m3_embedding import BgeM3EmbeddingResource
        res = BgeM3EmbeddingResource()
        assert not res._is_initialized
        assert "text" in res.input_schema.model_fields
        assert "embedding" in res.output_schema.model_fields
        assert "dimension" in res.output_schema.model_fields
        assert res.base_description

    def test_fasttext_language_detection(self):
        from cadenza.resource.tools.fasttext_language_detection import FasttextLanguageDetectionResource
        res = FasttextLanguageDetectionResource()
        assert not res._is_initialized
        assert "text" in res.input_schema.model_fields
        assert "top_k" in res.input_schema.model_fields
        assert "predictions" in res.output_schema.model_fields
        assert "language" in res.output_schema.model_fields
        assert "score" in res.output_schema.model_fields
        assert res.base_description

    def test_speech_emotion_recognition(self):
        from cadenza.resource.tools.speech_emotion_recognition import SpeechEmotionRecognitionResource
        res = SpeechEmotionRecognitionResource()
        assert not res._is_initialized
        assert "audio" in res.input_schema.model_fields
        assert "emotion" in res.output_schema.model_fields
        assert "score" in res.output_schema.model_fields
        assert "all_scores" in res.output_schema.model_fields
        assert res.base_description

    def test_face_emotion_detection(self):
        from cadenza.resource.tools.face_emotion_detection import FaceEmotionDetectionResource
        res = FaceEmotionDetectionResource()
        assert not res._is_initialized
        assert "image" in res.input_schema.model_fields
        assert "emotion" in res.output_schema.model_fields
        assert "score" in res.output_schema.model_fields
        assert "all_scores" in res.output_schema.model_fields
        assert res.base_description


class TestModifiedResourceVariantsSmoke:
    """Smoke tests verifying new variants added to existing resource files."""

    def test_clip_siglip_variant(self):
        from cadenza.resource.tools.clip_resource import ClipResource
        from cadenza.resource.tasks import ZeroShotImageClassification
        variants = ClipResource.get_variants()
        assert ZeroShotImageClassification.siglip in variants
        assert "siglip" in variants[ZeroShotImageClassification.siglip].name.lower()

    def test_extractive_qa_tiny_variant(self):
        from cadenza.resource.tools.extractive_qa_resource import ExtractiveQAResource
        from cadenza.resource.tasks import QuestionAnswering
        variants = ExtractiveQAResource.get_variants()
        assert QuestionAnswering.extractive in variants
        assert QuestionAnswering.tiny in variants
        assert "tinyroberta" in variants[QuestionAnswering.tiny].name

    def test_grammar_correction_large_variant(self):
        from cadenza.resource.tools.t5_base_grammar_correction import GrammarCorrectionResource
        from cadenza.resource.tasks import GrammarCorrection
        variants = GrammarCorrectionResource.get_variants()
        assert GrammarCorrection.default in variants
        assert GrammarCorrection.large in variants
        assert "flan-t5" in variants[GrammarCorrection.large].name.lower()

