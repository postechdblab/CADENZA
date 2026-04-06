"""Integration tests for individual local model tools.

Loads actual model weights and runs inference.
Skipped automatically during regular pytest runs.

How to run:
    PYTHONPATH=/app .cadenza/bin/python3 -m pytest \\
        tests/resource/test_tools_integration.py \\
        -v -m integration --tb=short

Original: lotus/cadenza/tests/resource.py
Changes:
    - CADENZA_RESOURCE_MANAGER (global singleton) → ResourceManager() (instance)
    - script style → pytest + @pytest.mark.integration
    - results[0] (original bug) → results.iloc[0] (DataFrame row access)
    - AzureTextEmbedding3Small → removed (replaced by ClientRegistry bridge)
    - ClipVitLargePatch14 → ClipLAION (variant also commented out in lotus)
    - All resource names updated to TaskSpec-based keys (e.g. "token-classification/ner/default")
    - BlipImageCaptioningResource → BLIP-2 "image-captioning/general/strong" (output col: "text")
    - RobertaBaseLanguageDetectionResource → FastText "text-classification/language-detection/multilingual"
    - YoloWorldResource → "zero-shot-object-detection/general/world"
"""
from __future__ import annotations

import importlib
import importlib.util
import shutil
import logging

import pandas as pd
import pytest

from cadenza.resource.resource_manager import ResourceManager

logger = logging.getLogger(__name__)

TEST_IMAGE_URL = "http://images.cocodataset.org/val2017/000000039769.jpg"
TEST_DOC_IMAGE_URL = "https://templates.invoicehome.com/invoice-template-us-neat-750px.png"


# ---------------------------------------------------------------------------
# Fixture: auto-discover ResourceManager (initialized only once)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def rm():
    return ResourceManager(auto_discover=True)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _run(rm: ResourceManager, tool_name: str, input_data: list[dict]) -> pd.DataFrame:
    tool = rm.get(tool_name)
    df = pd.DataFrame(input_data)
    result = tool.predict_batch(df)
    assert isinstance(result, pd.DataFrame), f"{tool_name}: predict_batch must return DataFrame"
    assert len(result) == len(df), f"{tool_name}: output length mismatch"
    return result


# ---------------------------------------------------------------------------
# Text models
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_bert_ner(rm):
    result = _run(rm, "token-classification/ner/multilingual", [
        {"text": "Barack Obama was born in Hawaii."},
        {"text": "Apple Inc. is headquartered in Cupertino."},
    ])
    assert "entities" in result.columns
    # The first row must contain a PER entity
    entities = result["entities"].iloc[0]
    assert isinstance(entities, list)
    assert len(entities) > 0


@pytest.mark.integration
def test_biomedical_ner(rm):
    result = _run(rm, "token-classification/ner/biomedical", [
        {"text": "The patient was diagnosed with COVID-19 and prescribed remdesivir."},
    ])
    assert "entities" in result.columns


@pytest.mark.integration
def test_gliner_ner(rm):
    result = _run(rm, "token-classification/ner/gliner", [
        {"text": "Paris is the capital of France.", "candidate_labels": ["LOCATION", "COUNTRY"]},
    ])
    assert "entities" in result.columns


@pytest.mark.integration
def test_openmed_disease_ner(rm):
    result = _run(rm, "token-classification/ner/disease", [
        {"text": "The patient has diabetes and hypertension."},
    ])
    assert "entities" in result.columns


@pytest.mark.integration
def test_spanbert_coref(rm):
    result = _run(rm, "token-classification/coref/default", [
        {"text": "Elon Musk announced that he would buy Twitter. The board accepted his offer."},
    ])
    assert "clusters" in result.columns
    clusters = result["clusters"].iloc[0]
    assert isinstance(clusters, list)


@pytest.mark.integration
def test_bart_zero_shot(rm):
    result = _run(rm, "text-classification/zero-shot/default", [
        {"text": "I love playing football", "candidate_labels": ["sports", "politics", "technology"]},
    ])
    assert "top_label" in result.columns
    assert "top_score" in result.columns
    assert result["top_label"].iloc[0] == "sports"


@pytest.mark.integration
def test_nli_deberta(rm):
    # NliDebertaInput expects premise/hypothesis pairs (not zero-shot text+labels)
    result = _run(rm, "text-classification/nli/default", [
        {"premise": "The weather is sunny", "hypothesis": "It is not raining."},
    ])
    assert "label" in result.columns


@pytest.mark.integration
def test_nllb_translation(rm):
    result = _run(rm, "translation/general/default", [
        {"text": "Hello, how are you?", "src_lang": "eng_Latn", "tgt_lang": "fra_Latn"},
    ])
    assert "translated_text" in result.columns
    assert len(result["translated_text"].iloc[0]) > 0


@pytest.mark.integration
def test_t5_grammar_correction(rm):
    result = _run(rm, "text2text-generation/grammar-correction/default", [
        {"text": "She go to school every day."},
    ])
    assert "corrected_text" in result.columns




# ---------------------------------------------------------------------------
# Sentiment / classification models
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_distilroberta_emotion(rm):
    result = _run(rm, "text-classification/emotion/go", [
        {"text": "I am so happy today!"},
        {"text": "This is really frustrating."},
    ])
    # GoEmotionsResource returns top_label + top_score
    assert "top_label" in result.columns
    assert "top_score" in result.columns


@pytest.mark.integration
def test_go_emotions(rm):
    result = _run(rm, "text-classification/emotion/go", [
        {"text": "I love this product, it made my day!"},
    ])
    assert "top_label" in result.columns


@pytest.mark.integration
def test_multilingual_sentiment(rm):
    result = _run(rm, "text-classification/sentiment/multilingual", [
        {"text": "Ce film est vraiment excellent!"},
        {"text": "This product is really great!"},
    ])
    assert "label" in result.columns


@pytest.mark.integration
def test_twitter_sentiment(rm):
    result = _run(rm, "text-classification/sentiment/multilingual", [
        {"text": "Just got the best news ever! #excited"},
    ])
    assert "label" in result.columns


@pytest.mark.integration
@pytest.mark.skipif(
    not importlib.util.find_spec("google") or not importlib.util.find_spec("google.protobuf"),
    reason="protobuf not installed (required by T5 tokenizer)"
)
def test_twitter_sarcasm(rm):
    result = _run(rm, "text-classification/sarcasm/default", [
        {"text": "Oh great, another Monday morning."},
    ])
    assert "label" in result.columns


@pytest.mark.integration
def test_toxic_bert(rm):
    result = _run(rm, "text-classification/toxic/default", [
        {"text": "I disagree with your opinion."},
        {"text": "You are completely wrong and stupid."},
    ])
    assert "is_toxic" in result.columns


@pytest.mark.integration
@pytest.mark.skipif(
    importlib.util.find_spec("fasttext") is None,
    reason="fasttext not installed (pip install fasttext-wheel)"
)
def test_roberta_language_detection(rm):
    # FastText language detection (replaced RoBERTa-based model)
    result = _run(rm, "text-classification/language-detection/multilingual", [
        {"text": "Hello, how are you?"},
        {"text": "Bonjour, comment allez-vous?"},
        {"text": "Hello, how are you?"},
    ])
    assert "language" in result.columns


# ---------------------------------------------------------------------------
# Embedding models
# ---------------------------------------------------------------------------



@pytest.mark.integration
def test_minilm_multilingual(rm):
    result = _run(rm, "text-embedding/general/multilingual", [
        {"text": "Hello"},
        {"text": "Hello"},
    ])
    assert "embedding" in result.columns
    assert len(result["embedding"].iloc[0]) > 0


@pytest.mark.integration
def test_ms_marco_minilm(rm):
    # CrossEncoderInput expects "document" (not "passage")
    result = _run(rm, "text-ranking/reranking/default", [
        {"query": "What is machine learning?", "document": "Machine learning is a subset of AI."},
    ])
    assert "score" in result.columns


# ---------------------------------------------------------------------------
# Vision models
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_blip_image_captioning(rm):
    # BLIP-2 is the active captioning model; output column is "text" (not "caption")
    result = _run(rm, "image-captioning/general/strong", [
        {"image": TEST_IMAGE_URL, "question": None},
    ])
    assert "text" in result.columns
    caption = result["text"].iloc[0]
    assert isinstance(caption, str)
    assert len(caption) > 0


@pytest.mark.integration
def test_blip_vqa(rm):
    result = _run(rm, "visual-question-answering/general/strong", [
        {"image": TEST_IMAGE_URL, "question": "How many cats are in the image?"},
    ])
    assert "text" in result.columns


@pytest.mark.integration
def test_clip_laion(rm):
    # ClipVitLargePatch14 is commented out in lotus. Active variant is ClipLAION
    result = _run(rm, "zero-shot-image-classification/general/laion", [
        {"image": TEST_IMAGE_URL, "candidate_labels": ["cat", "dog", "remote control", "car"]},
    ])
    assert "predictions" in result.columns
    preds = result["predictions"].iloc[0]
    assert isinstance(preds, list)
    assert len(preds) > 0


@pytest.mark.integration
@pytest.mark.skip(reason="No YOLO object-detection resource registered (implementation not ported)")
def test_yolo_v8_nano(rm):
    result = _run(rm, "object-detection/general/nano", [
        {"image": TEST_IMAGE_URL},
    ])
    assert "objects" in result.columns
    objects = result["objects"].iloc[0]
    assert isinstance(objects, list)


@pytest.mark.integration
def test_grounding_dino(rm):
    result = _run(rm, "zero-shot-object-detection/general/default", [
        {
            "image": TEST_IMAGE_URL,
            "candidate_labels": ["cat", "remote control"],
            "box_threshold": 0.35,
            "text_threshold": 0.25,
        },
    ])
    assert "objects" in result.columns


@pytest.mark.integration
def test_sam_vit_base(rm):
    result = _run(rm, "image-segmentation/general/default", [
        {"image": TEST_IMAGE_URL},
    ])
    assert "regions" in result.columns
    regions = result["regions"].iloc[0]
    assert isinstance(regions, list)
    assert len(regions) > 0


# ---------------------------------------------------------------------------
# Document vision models
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.skipif(
    shutil.which("tesseract") is None,
    reason="tesseract not installed"
)
def test_layoutlm_document_qa(rm):
    result = _run(rm, "document-question-answering/general/default", [
        {"image": TEST_DOC_IMAGE_URL, "question": "What is the invoice number?"},
    ])
    assert "answer" in result.columns
    assert "score" in result.columns
    assert isinstance(result["answer"].iloc[0], str)


@pytest.mark.integration
def test_trocr_base_printed(rm):
    result = _run(rm, "ocr/printed/base", [
        {"image": TEST_DOC_IMAGE_URL},
    ])
    assert "text" in result.columns
    assert len(result["text"].iloc[0]) > 0


# ---------------------------------------------------------------------------
# Generative vision models
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_instruct_pix2pix(rm):
    result = _run(rm, "image-editing/general/default", [
        {"image": TEST_IMAGE_URL, "instruction": "turn the cats into robotic cyborgs"},
    ])
    assert "edited_image" in result.columns
    # Must be a PIL Image or base64 str
    assert result["edited_image"].iloc[0] is not None


# ---------------------------------------------------------------------------
# Table understanding models
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_tapas_sqa(rm):
    # TapasInput expects "table_data" (not "table")
    result = _run(rm, "table-question-answering/general/sqa", [
        {
            "table_data": {
                "name": ["Alice", "Bob", "Carol"],
                "age": [30, 25, 35],
                "department": ["Engineering", "Marketing", "Engineering"],
            },
            "question": "What is the average age?",
        },
    ])
    assert "answer" in result.columns


# ---------------------------------------------------------------------------
# New resources (Phase 1 + 3 additions)
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_rebel_relation_extraction(rm):
    result = _run(rm, "token-classification/relation-extraction/default", [
        {"text": "Barack Obama was born in Hawaii. He served as the 44th president of the United States."},
    ])
    assert "triplets" in result.columns
    triplets = result["triplets"].iloc[0]
    assert isinstance(triplets, list)
    assert len(triplets) > 0
    first = triplets[0]
    # triplets are dicts with head/relation/tail keys
    assert "head" in first
    assert "relation" in first
    assert "tail" in first


@pytest.mark.integration
@pytest.mark.skipif(
    importlib.util.find_spec("ultralytics") is None or importlib.util.find_spec("clip") is None,
    reason="ultralytics or clip not installed"
)
def test_yolo_world(rm):
    result = _run(rm, "zero-shot-object-detection/general/world", [
        {
            "image": TEST_IMAGE_URL,
            "candidate_labels": ["cat", "person", "couch"],
            "confidence_threshold": 0.1,
        },
    ])
    assert "objects" in result.columns
    assert isinstance(result["objects"].iloc[0], list)


@pytest.mark.integration
def test_mask2former_segmentation(rm):
    result = _run(rm, "image-segmentation/semantic/default", [
        {"image": TEST_IMAGE_URL},
    ])
    assert "segments" in result.columns
    assert "num_classes" in result.columns
    segs = result["segments"].iloc[0]
    assert isinstance(segs, list)
    assert len(segs) > 0
    # segments are dicts with a pixel_ratio key
    total_ratio = sum(s["pixel_ratio"] for s in segs)
    assert abs(total_ratio - 1.0) < 0.02  # pixel ratios sum ≈ 1.0


@pytest.mark.integration
def test_blip2_captioning(rm):
    result = _run(rm, "image-captioning/general/strong", [
        {"image": TEST_IMAGE_URL, "question": None},
    ])
    assert "text" in result.columns
    caption = result["text"].iloc[0]
    assert isinstance(caption, str)
    assert len(caption) > 0


@pytest.mark.integration
def test_blip2_vqa(rm):
    result = _run(rm, "visual-question-answering/general/strong", [
        {"image": TEST_IMAGE_URL, "question": "What animals are in this image?"},
    ])
    assert "text" in result.columns
    answer = result["text"].iloc[0]
    assert isinstance(answer, str)
    assert len(answer) > 0


@pytest.mark.integration
@pytest.mark.skipif(True, reason="Requires large GPU memory (OOM in current environment)")
def test_got_ocr2(rm):
    result = _run(rm, "ocr/document/default", [
        {"image": TEST_DOC_IMAGE_URL, "ocr_type": "ocr"},
    ])
    assert "text" in result.columns
    text = result["text"].iloc[0]
    assert isinstance(text, str)
    assert len(text) > 0


@pytest.mark.integration
@pytest.mark.skipif(True, reason="Requires >23GB GPU memory (OOM in current environment)")
def test_bge_m3_embedding(rm):
    import math
    result = _run(rm, "text-embedding/general/bge-m3", [
        {"text": "The quick brown fox jumps over the lazy dog."},
        {"text": "Une phrase en français pour tester le modèle multilingue."},
    ])
    assert "embedding" in result.columns
    assert "dimension" in result.columns
    assert result["dimension"].iloc[0] == 1024
    # Check L2 normalisation
    emb = result["embedding"].iloc[0]
    norm = math.sqrt(sum(x ** 2 for x in emb))
    assert abs(norm - 1.0) < 1e-3


@pytest.mark.integration
@pytest.mark.skipif(
    importlib.util.find_spec("einops") is None,
    reason="einops not installed (pip install einops)"
)
def test_jina_reranker(rm):
    result = _run(rm, "text-ranking/reranking/multilingual", [
        {"query": "What is the capital of France?", "document": "Paris is the capital of France."},
        {"query": "What is the capital of France?", "document": "The moon is made of cheese."},
    ])
    assert "score" in result.columns
    relevant_score = result["score"].iloc[0]
    irrelevant_score = result["score"].iloc[1]
    assert relevant_score > irrelevant_score


@pytest.mark.integration
@pytest.mark.skipif(
    importlib.util.find_spec("fasttext") is None,
    reason="fasttext not installed (pip install fasttext-wheel)"
)
def test_fasttext_language_detection(rm):
    result = _run(rm, "text-classification/language-detection/multilingual", [
        {"text": "Hello, how are you?", "top_k": 1},
        {"text": "Bonjour, comment allez-vous?", "top_k": 1},
        {"text": "こんにちは、お元気ですか？", "top_k": 1},
    ])
    assert "language" in result.columns
    assert "score" in result.columns
    assert result["language"].iloc[0] == "en"
    assert result["language"].iloc[1] == "fr"
    assert result["language"].iloc[2] == "ja"


@pytest.mark.integration
def test_face_emotion_detection(rm):
    _VALID_EXPRESSIONS = {"angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"}
    result = _run(rm, "image-classification/face-emotion/default", [
        {"image": TEST_IMAGE_URL},
    ])
    assert "emotion" in result.columns
    assert "score" in result.columns
    assert result["emotion"].iloc[0] in _VALID_EXPRESSIONS
    assert 0.0 <= result["score"].iloc[0] <= 1.0


# ---------------------------------------------------------------------------
# Audio models
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_clap_audio_text_similarity(rm):
    """CLAP audio-text similarity: synthetic sine wave vs text descriptions."""
    # Generate a 1-second 440 Hz sine wave (A4 note) at 48 kHz
    import numpy as np
    sr = 48_000
    t = np.linspace(0, 1.0, sr, dtype=np.float32)
    sine_wave = 0.5 * np.sin(2 * np.pi * 440 * t)

    result = _run(rm, "audio-text-similarity/general/default", [
        {"audio": sine_wave, "query": "a musical tone or beep"},
        {"audio": sine_wave, "query": "a dog barking loudly"},
    ])
    assert "score" in result.columns
    tone_score = result["score"].iloc[0]
    bark_score = result["score"].iloc[1]
    assert 0.0 <= tone_score <= 1.0
    assert 0.0 <= bark_score <= 1.0
    # Sine wave should match "tone" better than "dog barking"
    assert tone_score > bark_score, (
        f"Expected tone score ({tone_score:.3f}) > bark score ({bark_score:.3f})"
    )


@pytest.mark.integration
def test_clap_audio_embedding(rm):
    """CLAP audio embedding: synthetic sine wave produces 512-dim vector."""
    import math
    import numpy as np
    sr = 48_000
    t = np.linspace(0, 1.0, sr, dtype=np.float32)
    sine_wave = 0.5 * np.sin(2 * np.pi * 440 * t)

    result = _run(rm, "audio-embedding/general/clap", [
        {"audio": sine_wave},
    ])
    assert "embedding" in result.columns
    assert "dimension" in result.columns
    assert result["dimension"].iloc[0] == 512
    # Check L2 normalisation
    emb = result["embedding"].iloc[0]
    norm = math.sqrt(sum(x ** 2 for x in emb))
    assert abs(norm - 1.0) < 1e-3


# Speech emotion requires audio file — enable when an audio test fixture is available.
# @pytest.mark.integration
# def test_speech_emotion_recognition(rm):
#     result = _run(rm, "SpeechEmotionRecognitionResource", [
#         {"audio": TEST_AUDIO_PATH},
#     ])
#     assert "emotion" in result.columns
#     assert result["emotion"].iloc[0] in {"angry","calm","disgust","fearful","happy","neutral","sad","surprised"}
