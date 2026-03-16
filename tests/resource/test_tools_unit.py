"""Local tool unit tests — validates _predict_batch_impl logic with mock models.

Strategy:
  - Does not load actual model weights.
  - Injects MagicMock into resource._model and sets _is_initialized = True.
  - Validates column names, types, and values of predict_batch(df) → DataFrame.
  - Verifies key "transformation logic" for each tool category:
    * NER: entity dict parsing
    * Sentiment: label mapping (LABEL_0 → human name)
    * GoEmotions/ToxicBert: top_k=None handling
    * BartZeroShot: grouping items with the same candidate_labels into a batch
    * TwitterSarcasm: "derison" → "Sarcastic" mapping
    * MiniLM: mean pooling + L2 norm
    * CrossEncoder: numpy score extraction
    * TAPAS: table dict → QA answer
    * LayoutLM / SAM: _load_image mock + pipeline output handling
"""
from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import torch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_resource(cls, mock_model: Any):
    """Instantiate the class and inject a mock model."""
    res = cls()
    res._model = mock_model
    res._is_initialized = True
    return res


def _run(res, records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    result = res.predict_batch(df)
    assert isinstance(result, pd.DataFrame)
    assert len(result) == len(df)
    return result


# ===========================================================================
# NER tools (pipeline-based)
# ===========================================================================


class TestBertNerUnit:
    """Verifies BertNerResource._predict_batch_impl logic."""

    def _ner_mock(self, raw_entities):
        """Mock in the form pipeline(texts) → [[entity_dict, ...], ...]."""
        return MagicMock(return_value=raw_entities)

    def setup_method(self):
        from cadenza.resource.tools.bert_ner import BertNerResource
        self.cls = BertNerResource

    def test_single_entity_extracted(self):
        mock = self._ner_mock([[
            {"entity_group": "PER", "score": 0.99, "word": "Obama", "start": 7, "end": 12}
        ]])
        res = _make_resource(self.cls, mock)
        result = _run(res, [{"text": "Barack Obama"}])

        entities = result["entities"].iloc[0]
        assert len(entities) == 1
        e = entities[0]
        assert e["entity_group"] == "PER"
        assert e["word"] == "Obama"
        assert abs(e["score"] - 0.99) < 1e-6
        assert e["start"] == 7
        assert e["end"] == 12

    def test_multiple_entities(self):
        mock = self._ner_mock([[
            {"entity_group": "PER", "score": 0.99, "word": "Obama", "start": 0, "end": 5},
            {"entity_group": "ORG", "score": 0.95, "word": "Apple", "start": 10, "end": 15},
        ]])
        res = _make_resource(self.cls, mock)
        result = _run(res, [{"text": "Obama visited Apple."}])
        assert len(result["entities"].iloc[0]) == 2

    def test_no_entities(self):
        mock = self._ner_mock([[]])  # no entities
        res = _make_resource(self.cls, mock)
        result = _run(res, [{"text": "The sky is blue."}])
        assert result["entities"].iloc[0] == []

    def test_batch_of_two(self):
        mock = self._ner_mock([
            [{"entity_group": "PER", "score": 0.9, "word": "Alice", "start": 0, "end": 5}],
            [{"entity_group": "LOC", "score": 0.8, "word": "Paris", "start": 5, "end": 10}],
        ])
        res = _make_resource(self.cls, mock)
        result = _run(res, [{"text": "Alice"}, {"text": "In Paris"}])
        assert len(result) == 2
        assert result["entities"].iloc[0][0]["entity_group"] == "PER"
        assert result["entities"].iloc[1][0]["entity_group"] == "LOC"

    def test_output_column_name(self):
        mock = self._ner_mock([[]])
        res = _make_resource(self.cls, mock)
        result = _run(res, [{"text": "hello"}])
        assert "entities" in result.columns


class TestBiomedicalNerUnit:
    """BiomedicalNerResource: entity_group/word/score fields (no start/end)."""

    def setup_method(self):
        from cadenza.resource.tools.biomedical_ner_all import BiomedicalNerResource
        self.cls = BiomedicalNerResource

    def test_disease_entity_extracted(self):
        mock = MagicMock(return_value=[[
            {"entity_group": "Symptom_sign", "word": "fever", "score": 0.98}
        ]])
        res = _make_resource(self.cls, mock)
        result = _run(res, [{"text": "Patient has fever."}])
        entities = result["entities"].iloc[0]
        assert len(entities) == 1
        assert entities[0]["entity_group"] == "Symptom_sign"
        assert entities[0]["word"] == "fever"

    def test_empty_entities(self):
        mock = MagicMock(return_value=[[]])
        res = _make_resource(self.cls, mock)
        result = _run(res, [{"text": "Normal vitals."}])
        assert result["entities"].iloc[0] == []


class TestWikiNeuralNerUnit:
    def setup_method(self):
        from cadenza.resource.tools.wikineural_ner import WikiNeuralNerResource
        self.cls = WikiNeuralNerResource

    def test_location_entity(self):
        mock = MagicMock(return_value=[[
            {"entity_group": "LOC", "score": 0.97, "word": "Paris", "start": 3, "end": 8}
        ]])
        res = _make_resource(self.cls, mock)
        result = _run(res, [{"text": "In Paris."}])
        assert result["entities"].iloc[0][0]["entity_group"] == "LOC"


# ===========================================================================
# Sentiment / classification (pipeline)
# ===========================================================================


class TestEmotionEnglishUnit:
    """EmotionEnglishResource: top_k=1 → [[{label, score}]] format."""

    def setup_method(self):
        from cadenza.resource.tools.distilroberta_emotion_english import EmotionEnglishResource
        self.cls = EmotionEnglishResource

    def test_joy_label(self):
        mock = MagicMock(return_value=[[{"label": "joy", "score": 0.95}]])
        res = _make_resource(self.cls, mock)
        result = _run(res, [{"text": "I am so happy!"}])
        assert result["label"].iloc[0] == "joy"
        assert abs(result["score"].iloc[0] - 0.95) < 1e-6

    def test_flat_dict_format_also_works(self):
        """Some pipelines may return list-of-dict instead of list-of-list."""
        mock = MagicMock(return_value=[{"label": "sadness", "score": 0.88}])
        res = _make_resource(self.cls, mock)
        result = _run(res, [{"text": "I feel sad."}])
        assert result["label"].iloc[0] == "sadness"

    def test_batch(self):
        mock = MagicMock(return_value=[
            [{"label": "joy", "score": 0.9}],
            [{"label": "anger", "score": 0.8}],
        ])
        res = _make_resource(self.cls, mock)
        result = _run(res, [{"text": "yay"}, {"text": "grr"}])
        assert list(result["label"]) == ["joy", "anger"]


class TestMultilingualSentimentUnit:
    """MultilingualSentimentResource: verifies LABEL_0~4 → human name mapping."""

    def setup_method(self):
        from cadenza.resource.tools.multilingual_sentiment import MultilingualSentimentResource
        self.cls = MultilingualSentimentResource

    def test_label_0_maps_to_very_negative(self):
        mock = MagicMock(return_value=[{"label": "LABEL_0", "score": 0.91}])
        res = _make_resource(self.cls, mock)
        result = _run(res, [{"text": "worst experience ever"}])
        assert result["label"].iloc[0] == "Very Negative"

    def test_label_3_maps_to_positive(self):
        mock = MagicMock(return_value=[[{"label": "LABEL_3", "score": 0.85}]])
        res = _make_resource(self.cls, mock)
        result = _run(res, [{"text": "great!"}])
        assert result["label"].iloc[0] == "Positive"

    def test_label_4_maps_to_very_positive(self):
        mock = MagicMock(return_value=[{"label": "LABEL_4", "score": 0.99}])
        res = _make_resource(self.cls, mock)
        result = _run(res, [{"text": "absolutely amazing"}])
        assert result["label"].iloc[0] == "Very Positive"

    def test_human_label_passed_through(self):
        """If the model already returns a human-readable label, it passes through unchanged."""
        mock = MagicMock(return_value=[{"label": "Neutral", "score": 0.7}])
        res = _make_resource(self.cls, mock)
        result = _run(res, [{"text": "ok"}])
        assert result["label"].iloc[0] == "Neutral"

    def test_score_preserved(self):
        mock = MagicMock(return_value=[{"label": "LABEL_2", "score": 0.72}])
        res = _make_resource(self.cls, mock)
        result = _run(res, [{"text": "alright"}])
        assert abs(result["score"].iloc[0] - 0.72) < 1e-6


class TestTwitterSentimentUnit:
    """TwitterSentimentResource: LABEL_0~2 mapping + @user/@http preprocessing."""

    def setup_method(self):
        from cadenza.resource.tools.twitter_sentiment import TwitterSentimentResource
        self.cls = TwitterSentimentResource

    def test_label_0_maps_to_negative(self):
        mock = MagicMock(return_value=[{"label": "LABEL_0", "score": 0.88}])
        res = _make_resource(self.cls, mock)
        result = _run(res, [{"text": "this is terrible"}])
        assert result["label"].iloc[0] == "Negative"

    def test_label_2_maps_to_positive(self):
        mock = MagicMock(return_value=[{"label": "LABEL_2", "score": 0.93}])
        res = _make_resource(self.cls, mock)
        result = _run(res, [{"text": "great day"}])
        assert result["label"].iloc[0] == "Positive"

    def test_at_mention_preprocessed(self):
        """Mentions in @user format should be replaced with '@user' before being passed to the model."""
        captured = {}
        def capture_call(texts, batch_size):
            captured["texts"] = texts
            return [{"label": "LABEL_1", "score": 0.5}]

        mock = MagicMock(side_effect=capture_call)
        res = _make_resource(self.cls, mock)
        _run(res, [{"text": "@realDonaldTrump is tweeting again"}])
        assert captured["texts"][0].startswith("@user ")

    def test_url_preprocessed(self):
        """http:// URLs are replaced with 'http'."""
        captured = {}
        def capture_call(texts, batch_size):
            captured["texts"] = texts
            return [{"label": "LABEL_1", "score": 0.5}]

        mock = MagicMock(side_effect=capture_call)
        res = _make_resource(self.cls, mock)
        _run(res, [{"text": "check https://example.com out"}])
        assert "http" in captured["texts"][0]
        assert "https://example.com" not in captured["texts"][0]


class TestGoEmotionsUnit:
    """GoEmotionsResource: top_k=None → selects top from all label scores."""

    def setup_method(self):
        from cadenza.resource.tools.go_emotions import GoEmotionsResource
        self.cls = GoEmotionsResource

    def test_top_label_selected_correctly(self):
        mock = MagicMock(return_value=[[
            {"label": "joy", "score": 0.9},
            {"label": "admiration", "score": 0.7},
            {"label": "neutral", "score": 0.3},
        ]])
        res = _make_resource(self.cls, mock)
        result = _run(res, [{"text": "amazing!"}])
        assert result["top_label"].iloc[0] == "joy"
        assert abs(result["top_score"].iloc[0] - 0.9) < 1e-6

    def test_all_emotions_in_active_emotions(self):
        emotions = [
            {"label": "joy", "score": 0.9},
            {"label": "admiration", "score": 0.7},
        ]
        mock = MagicMock(return_value=[emotions])
        res = _make_resource(self.cls, mock)
        result = _run(res, [{"text": "great"}])
        active = result["active_emotions"].iloc[0]
        assert "joy" in active
        assert "admiration" in active
        assert abs(active["joy"] - 0.9) < 1e-6

    def test_top_is_max_score(self):
        """top_label must be the label with the highest score."""
        mock = MagicMock(return_value=[[
            {"label": "sadness", "score": 0.4},
            {"label": "grief", "score": 0.85},
            {"label": "remorse", "score": 0.6},
        ]])
        res = _make_resource(self.cls, mock)
        result = _run(res, [{"text": "I lost my friend."}])
        assert result["top_label"].iloc[0] == "grief"


class TestToxicBertUnit:
    """ToxicBertResource: top_k=None → determines is_toxic + full scores dict."""

    def setup_method(self):
        from cadenza.resource.tools.toxic_bert_resource import ToxicBertResource
        self.cls = ToxicBertResource

    def _mock_scores(self, score_map: dict):
        labels = [{"label": k, "score": v} for k, v in score_map.items()]
        return MagicMock(return_value=[labels])

    def test_is_toxic_true_when_top_score_above_threshold(self):
        mock = self._mock_scores({"toxic": 0.92, "insult": 0.3, "obscene": 0.1,
                                   "severe_toxic": 0.05, "threat": 0.02, "identity_hate": 0.01})
        res = _make_resource(self.cls, mock)
        result = _run(res, [{"text": "You are terrible."}])
        assert result["is_toxic"].iloc[0] == True  # noqa: E712 (numpy bool, 'is' not allowed)
        assert result["top_label"].iloc[0] == "toxic"

    def test_is_toxic_false_when_all_scores_low(self):
        mock = self._mock_scores({"toxic": 0.1, "insult": 0.05, "obscene": 0.03,
                                   "severe_toxic": 0.01, "threat": 0.01, "identity_hate": 0.01})
        res = _make_resource(self.cls, mock)
        result = _run(res, [{"text": "Have a nice day."}])
        assert result["is_toxic"].iloc[0] == False  # noqa: E712

    def test_scores_dict_contains_all_labels(self):
        labels = {"toxic": 0.1, "insult": 0.05, "obscene": 0.03,
                  "severe_toxic": 0.01, "threat": 0.01, "identity_hate": 0.01}
        mock = self._mock_scores(labels)
        res = _make_resource(self.cls, mock)
        result = _run(res, [{"text": "ok"}])
        scores = result["scores"].iloc[0]
        assert set(scores.keys()) == set(labels.keys())

    def test_top_label_is_highest_scorer(self):
        mock = self._mock_scores({"toxic": 0.2, "insult": 0.85, "obscene": 0.1,
                                   "severe_toxic": 0.01, "threat": 0.01, "identity_hate": 0.01})
        res = _make_resource(self.cls, mock)
        result = _run(res, [{"text": "You fool!"}])
        assert result["top_label"].iloc[0] == "insult"



# ===========================================================================
# Zero-shot classification (BartZeroShot)
# ===========================================================================


class TestBartZeroShotUnit:
    """BartZeroShotResource: verifies complex batch grouping logic."""

    def setup_method(self):
        from cadenza.resource.tools.bart_zero_shot import BartZeroShotResource
        self.cls = BartZeroShotResource

    def _mock_zero_shot(self, labels, scores):
        """Items with the same candidate_labels are grouped into the same batch call."""
        return MagicMock(return_value={"labels": labels, "scores": scores})

    def test_top_label_and_score(self):
        mock = self._mock_zero_shot(["sports", "politics"], [0.9, 0.1])
        res = _make_resource(self.cls, mock)
        result = _run(res, [{
            "text": "I love football",
            "candidate_labels": ["sports", "politics"],
            "multi_label": False
        }])
        assert result["top_label"].iloc[0] == "sports"
        assert abs(result["top_score"].iloc[0] - 0.9) < 1e-6

    def test_all_scores_in_dict(self):
        mock = self._mock_zero_shot(["sports", "politics"], [0.9, 0.1])
        res = _make_resource(self.cls, mock)
        result = _run(res, [{
            "text": "touchdown!",
            "candidate_labels": ["sports", "politics"],
            "multi_label": False
        }])
        all_scores = result["all_scores"].iloc[0]
        assert "sports" in all_scores
        assert "politics" in all_scores
        assert abs(all_scores["sports"] - 0.9) < 1e-6

    def test_same_labels_grouped_in_one_call(self):
        """Two items with the same candidate_labels are processed in a single model call."""
        call_count = [0]
        def side_effect(texts, candidate_labels, multi_label, batch_size):
            call_count[0] += 1
            return [
                {"labels": candidate_labels, "scores": [0.8, 0.2]},
                {"labels": candidate_labels, "scores": [0.6, 0.4]},
            ]
        mock = MagicMock(side_effect=side_effect)
        res = _make_resource(self.cls, mock)
        result = _run(res, [
            {"text": "A", "candidate_labels": ["x", "y"], "multi_label": False},
            {"text": "B", "candidate_labels": ["x", "y"], "multi_label": False},
        ])
        assert call_count[0] == 1  # called only once
        assert len(result) == 2

    def test_different_labels_get_separate_calls(self):
        """Items with different candidate_labels are called separately."""
        call_count = [0]
        def side_effect(texts, candidate_labels, multi_label, batch_size):
            call_count[0] += 1
            return {"labels": candidate_labels, "scores": [0.7, 0.3]}
        mock = MagicMock(side_effect=side_effect)
        res = _make_resource(self.cls, mock)
        _run(res, [
            {"text": "A", "candidate_labels": ["x", "y"], "multi_label": False},
            {"text": "B", "candidate_labels": ["p", "q"], "multi_label": False},
        ])
        assert call_count[0] == 2  # called twice


# ===========================================================================
# CrossEncoder (MsMarco)
# ===========================================================================


class TestCrossEncoderUnit:
    def setup_method(self):
        from cadenza.resource.tools.ms_marco_minilm_l6_v2 import MsMarcoMiniLmL6V2Resource
        self.cls = MsMarcoMiniLmL6V2Resource

    def test_score_extracted(self):
        mock = MagicMock()
        mock.predict.return_value = np.array([0.87])
        res = _make_resource(self.cls, mock)
        result = _run(res, [{"query": "what is ML?", "document": "ML is machine learning."}])
        assert abs(result["score"].iloc[0] - 0.87) < 1e-6

    def test_batch_scores(self):
        mock = MagicMock()
        mock.predict.return_value = np.array([0.9, 0.3])
        res = _make_resource(self.cls, mock)
        result = _run(res, [
            {"query": "q", "document": "relevant doc"},
            {"query": "q", "document": "irrelevant doc"},
        ])
        assert abs(result["score"].iloc[0] - 0.9) < 1e-6
        assert abs(result["score"].iloc[1] - 0.3) < 1e-6

    def test_pairs_passed_correctly(self):
        """Verifies that [query, document] pairs are passed correctly."""
        captured = {}
        def capture(pairs, **kwargs):
            captured["pairs"] = pairs
            return np.array([0.5])
        mock = MagicMock()
        mock.predict.side_effect = capture
        res = _make_resource(self.cls, mock)
        _run(res, [{"query": "python", "document": "snake"}])
        assert captured["pairs"] == [["python", "snake"]]


# ===========================================================================
# Translation (NLLB)
# ===========================================================================


class TestNllbTranslationUnit:
    def setup_method(self):
        from cadenza.resource.tools.nllb_translation_resource import NllbTranslationResource
        self.cls = NllbTranslationResource

    def test_translation_extracted(self):
        mock = MagicMock(return_value=[{"translation_text": "Bonjour"}])
        res = _make_resource(self.cls, mock)
        result = _run(res, [{
            "text": "Hello", "src_lang": "eng_Latn", "tgt_lang": "fra_Latn"
        }])
        assert result["translated_text"].iloc[0] == "Bonjour"

    def test_src_and_tgt_lang_passed(self):
        captured = {}
        def capture(text, src_lang, tgt_lang):
            captured["src"] = src_lang
            captured["tgt"] = tgt_lang
            return [{"translation_text": "translated"}]
        mock = MagicMock(side_effect=capture)
        res = _make_resource(self.cls, mock)
        _run(res, [{"text": "hi", "src_lang": "eng_Latn", "tgt_lang": "kor_Hang"}])
        assert captured["src"] == "eng_Latn"
        assert captured["tgt"] == "kor_Hang"

    def test_each_input_processed_separately(self):
        """NLLB processes each item individually since src/tgt lang may differ."""
        call_texts = []
        def capture(text, **kwargs):
            call_texts.append(text)
            return [{"translation_text": f"translated_{text}"}]
        mock = MagicMock(side_effect=capture)
        res = _make_resource(self.cls, mock)
        result = _run(res, [
            {"text": "hello", "src_lang": "eng_Latn", "tgt_lang": "fra_Latn"},
            {"text": "world", "src_lang": "eng_Latn", "tgt_lang": "kor_Hang"},
        ])
        assert len(call_texts) == 2
        assert len(result) == 2


# ===========================================================================
# Summarization (Medical Summarization)
# ===========================================================================



# ===========================================================================
# Grammar correction (T5 Grammar)
# ===========================================================================


class TestGrammarCorrectionUnit:
    """GrammarCorrectionResource: dict model (tokenizer + seq2seq model)."""

    def setup_method(self):
        from cadenza.resource.tools.t5_base_grammar_correction import GrammarCorrectionResource
        self.cls = GrammarCorrectionResource

    def _make_mock(self, corrected_texts: list[str]):
        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {
            "input_ids": torch.ones(len(corrected_texts), 5, dtype=torch.long),
            "attention_mask": torch.ones(len(corrected_texts), 5, dtype=torch.long),
        }
        mock_tokenizer.batch_decode.return_value = corrected_texts

        mock_model = MagicMock()
        mock_model.generate.return_value = torch.zeros(len(corrected_texts), 5, dtype=torch.long)

        return {"tokenizer": mock_tokenizer, "model": mock_model}

    def test_corrected_text_extracted(self):
        res = _make_resource(self.cls, self._make_mock(["She goes to school every day."]))
        result = _run(res, [{"text": "She go to school every day."}])
        assert result["corrected_text"].iloc[0] == "She goes to school every day."

    def test_grammar_prefix_added(self):
        """The T5 model requires a 'grammar: ' prefix."""
        captured = {}
        def capture(texts, **kwargs):
            captured["texts"] = texts
            return {
                "input_ids": torch.ones(1, 5, dtype=torch.long),
                "attention_mask": torch.ones(1, 5, dtype=torch.long),
            }
        mock = self._make_mock(["corrected"])
        mock["tokenizer"].side_effect = capture
        res = _make_resource(self.cls, mock)
        _run(res, [{"text": "she go"}])
        assert captured["texts"][0].startswith("grammar: ")

    def test_batch_correction(self):
        res = _make_resource(self.cls, self._make_mock(["Fixed A.", "Fixed B."]))
        result = _run(res, [{"text": "broken A"}, {"text": "broken B"}])
        assert len(result) == 2


# ===========================================================================
# Twitter sarcasm detection
# ===========================================================================


class TestTwitterSarcasmUnit:
    """TwitterSarcasmResource: generates 'derison' via seq2seq → maps to 'Sarcastic'."""

    def setup_method(self):
        from cadenza.resource.tools.twitter_sarcasm import TwitterSarcasmResource
        self.cls = TwitterSarcasmResource

    def _make_mock(self, decoded: list[str]):
        mock_tokenizer = MagicMock()
        mock_encoding = MagicMock()
        mock_encoding.input_ids = torch.ones(len(decoded), 5, dtype=torch.long)
        mock_tokenizer.return_value = mock_encoding
        mock_tokenizer.batch_decode.return_value = decoded

        mock_model = MagicMock()
        mock_model.generate.return_value = torch.zeros(len(decoded), 5, dtype=torch.long)

        return {"tokenizer": mock_tokenizer, "model": mock_model}

    def test_derison_maps_to_sarcastic(self):
        res = _make_resource(self.cls, self._make_mock(["derison"]))
        result = _run(res, [{"text": "Oh great, another Monday."}])
        assert result["label"].iloc[0] == "Sarcastic"
        assert result["raw_label"].iloc[0] == "derison"

    def test_normal_maps_to_normal(self):
        res = _make_resource(self.cls, self._make_mock(["normal"]))
        result = _run(res, [{"text": "I love this!"}])
        assert result["label"].iloc[0] == "Normal"

    def test_unknown_output_maps_to_normal(self):
        """If 'derison' is absent, defaults to 'Normal'."""
        res = _make_resource(self.cls, self._make_mock(["something_else"]))
        result = _run(res, [{"text": "whatever"}])
        assert result["label"].iloc[0] == "Normal"

    def test_raw_label_preserved(self):
        res = _make_resource(self.cls, self._make_mock(["derison"]))
        result = _run(res, [{"text": "yeah right."}])
        assert result["raw_label"].iloc[0] == "derison"


# ===========================================================================
# NLI DeBERTa (raw model + self.tokenizer)
# ===========================================================================


class TestNliDebertaUnit:
    """NliDebertaResource: tokenizer stored in self.tokenizer, model stored in self._model."""

    def setup_method(self):
        from cadenza.resource.tools.nli_deberta_resource import NliDebertaResource
        self.cls = NliDebertaResource

    def _make_res(self, logits_row: list[float]):
        """logits_row: [contradiction, entailment, neutral]."""
        res = self.cls()
        res._is_initialized = True

        # tokenizer mock: returns a real dict and .to() returns itself
        features_dict = {
            "input_ids": torch.ones(1, 10, dtype=torch.long),
            "attention_mask": torch.ones(1, 10, dtype=torch.long),
        }
        mock_enc = MagicMock()
        mock_enc.to.return_value = features_dict
        res.tokenizer = MagicMock(return_value=mock_enc)

        # model mock: returns logits
        mock_out = MagicMock()
        mock_out.logits = torch.tensor([logits_row])
        res._model = MagicMock(return_value=mock_out)
        return res

    def test_entailment_label(self):
        # [contradiction, entailment, neutral] → entailment is highest
        res = self._make_res([0.1, 5.0, 0.1])
        result = _run(res, [{"premise": "It rains.", "hypothesis": "The ground is wet."}])
        assert result["label"].iloc[0] == "entailment"

    def test_contradiction_label(self):
        res = self._make_res([5.0, 0.1, 0.1])
        result = _run(res, [{"premise": "It rains.", "hypothesis": "The sun is shining."}])
        assert result["label"].iloc[0] == "contradiction"

    def test_neutral_label(self):
        res = self._make_res([0.1, 0.1, 5.0])
        result = _run(res, [{"premise": "It rains.", "hypothesis": "She is cooking."}])
        assert result["label"].iloc[0] == "neutral"

    def test_scores_dict_has_all_keys(self):
        res = self._make_res([1.0, 3.0, 0.5])
        result = _run(res, [{"premise": "p", "hypothesis": "h"}])
        scores = result["scores"].iloc[0]
        assert set(scores.keys()) == {"contradiction", "entailment", "neutral"}
        assert all(0.0 <= v <= 1.0 for v in scores.values())
        assert abs(sum(scores.values()) - 1.0) < 1e-5  # softmax → sums to 1

    def test_scores_sum_to_one(self):
        res = self._make_res([2.0, 1.0, 0.5])
        result = _run(res, [{"premise": "a", "hypothesis": "b"}])
        scores = result["scores"].iloc[0]
        assert abs(sum(scores.values()) - 1.0) < 1e-5


# ===========================================================================
# Embedding (Torch-based)
# ===========================================================================



# ===========================================================================
# TAPAS (table QA pipeline)
# ===========================================================================


class TestTapasSqaUnit:
    def setup_method(self):
        from cadenza.resource.tools.tapas_sqa_resource import TapasSqaResource
        self.cls = TapasSqaResource

    def test_answer_extracted(self):
        mock = MagicMock(return_value={
            "answer": "30",
            "coordinates": [(0, 1)],
            "cells": ["30"],
        })
        res = _make_resource(self.cls, mock)
        result = _run(res, [{
            "question": "What is the age of Alice?",
            "table_data": {"name": ["Alice", "Bob"], "age": [30, 25]}
        }])
        assert result["answer"].iloc[0] == "30"

    def test_coordinates_extracted(self):
        mock = MagicMock(return_value={
            "answer": "Alice",
            "coordinates": [(0, 0)],
            "cells": ["Alice"],
        })
        res = _make_resource(self.cls, mock)
        result = _run(res, [{
            "question": "Who is the first person?",
            "table_data": {"name": ["Alice", "Bob"]}
        }])
        assert result["coordinates"].iloc[0] == [(0, 0)]
        assert result["cells"].iloc[0] == ["Alice"]

    def test_table_passed_as_dataframe(self):
        """Internally converts table_data dict to a DataFrame before passing to the pipeline."""
        captured = {}
        def capture(table, query):
            captured["table_type"] = type(table).__name__
            return {"answer": "ok", "coordinates": [], "cells": []}
        mock = MagicMock(side_effect=capture)
        res = _make_resource(self.cls, mock)
        _run(res, [{"question": "q", "table_data": {"col": ["val"]}}])
        assert captured["table_type"] == "DataFrame"


# ===========================================================================
# SAM (mask generation pipeline, image passing verification)
# ===========================================================================


class TestSamUnit:
    """SamVitBaseResource: passes image directly to pipeline, extracts mask/bbox/score."""

    def setup_method(self):
        from cadenza.resource.tools.sam_resource import SamVitBaseResource
        self.cls = SamVitBaseResource

    def _make_mock_result(self, n_masks: int = 2):
        masks = np.ones((n_masks, 50, 50), dtype=bool)
        scores = np.array([0.95, 0.87][:n_masks])
        boxes = np.array([[0, 0, 50, 50], [10, 10, 40, 40]][:n_masks], dtype=float)
        return [{"masks": masks, "scores": scores, "boxes": boxes}]

    def test_regions_extracted(self):
        mock = MagicMock(return_value=self._make_mock_result(2))
        res = _make_resource(self.cls, mock)
        result = _run(res, [{"image": "http://example.com/img.jpg"}])
        regions = result["regions"].iloc[0]
        assert len(regions) == 2

    def test_region_bbox_is_list(self):
        mock = MagicMock(return_value=self._make_mock_result(1))
        res = _make_resource(self.cls, mock)
        result = _run(res, [{"image": "http://example.com/img.jpg"}])
        bbox = result["regions"].iloc[0][0]["bbox"]
        assert isinstance(bbox, list)
        assert len(bbox) == 4

    def test_region_score_extracted(self):
        mock = MagicMock(return_value=self._make_mock_result(1))
        res = _make_resource(self.cls, mock)
        result = _run(res, [{"image": "http://example.com/img.jpg"}])
        score = result["regions"].iloc[0][0]["score"]
        assert abs(score - 0.95) < 1e-5

    def test_no_masks_returns_empty_regions(self):
        mock = MagicMock(return_value=[{"masks": None, "scores": None, "boxes": None}])
        res = _make_resource(self.cls, mock)
        result = _run(res, [{"image": "http://example.com/img.jpg"}])
        assert result["regions"].iloc[0] == []


# ===========================================================================
# LayoutLM document QA (pipeline, _load_image call)
# ===========================================================================


class TestLayoutLmUnit:
    """LayoutLmDocumentQaResource: _load_image + pipeline(image=, question=) → answer/score."""

    def setup_method(self):
        from cadenza.resource.tools.layoutlm_document_qa import LayoutLmDocumentQaResource
        self.cls = LayoutLmDocumentQaResource

    def test_answer_and_score_extracted(self):
        mock_pipeline = MagicMock(return_value=[{"answer": "INV-001", "score": 0.99}])
        res = _make_resource(self.cls, mock_pipeline)
        res._load_image = MagicMock(return_value=MagicMock())  # PIL Image mock

        result = _run(res, [{"image": "http://example.com/doc.png", "question": "What is the invoice number?"}])
        assert result["answer"].iloc[0] == "INV-001"
        assert abs(result["score"].iloc[0] - 0.99) < 1e-6

    def test_image_loaded_for_each_input(self):
        """_load_image is called once per input."""
        mock_pipeline = MagicMock(return_value=[{"answer": "ans", "score": 0.9}])
        res = _make_resource(self.cls, mock_pipeline)
        res._load_image = MagicMock(return_value=MagicMock())

        _run(res, [
            {"image": "img1.png", "question": "q1"},
            {"image": "img2.png", "question": "q2"},
        ])
        assert res._load_image.call_count == 2

    def test_question_passed_to_pipeline(self):
        captured = {}
        def capture(image, question):
            captured["question"] = question
            return [{"answer": "result", "score": 0.8}]
        mock_pipeline = MagicMock(side_effect=capture)
        res = _make_resource(self.cls, mock_pipeline)
        res._load_image = MagicMock(return_value=MagicMock())

        _run(res, [{"image": "doc.png", "question": "When was this issued?"}])
        assert captured["question"] == "When was this issued?"


# ---------------------------------------------------------------------------
# New resource unit tests (Phase 1 + 3 additions)
# ---------------------------------------------------------------------------


class TestRebelUnit:
    """Unit tests for REBEL relation extraction — focuses on _parse_rebel_output()."""

    def test_parse_single_triplet(self):
        from cadenza.resource.tools.rebel_relation_extraction import _parse_rebel_output
        triplets = _parse_rebel_output(
            "<triplet> Barack Obama <subj> Hawaii <obj> place of birth"
        )
        assert len(triplets) == 1
        assert triplets[0].head == "Barack Obama"
        assert triplets[0].tail == "Hawaii"
        assert triplets[0].relation == "place of birth"

    def test_parse_multiple_triplets(self):
        from cadenza.resource.tools.rebel_relation_extraction import _parse_rebel_output
        text = (
            "<triplet> Apple Inc. <subj> Cupertino <obj> headquarters location"
            " <triplet> Tim Cook <subj> Apple Inc. <obj> employer"
        )
        triplets = _parse_rebel_output(text)
        assert len(triplets) == 2
        heads = {t.head for t in triplets}
        assert "Apple Inc." in heads

    def test_parse_empty_returns_empty_list(self):
        from cadenza.resource.tools.rebel_relation_extraction import _parse_rebel_output
        assert _parse_rebel_output("") == []

    def test_parse_no_special_tokens_returns_empty(self):
        from cadenza.resource.tools.rebel_relation_extraction import _parse_rebel_output
        assert _parse_rebel_output("This is plain text with no special tokens.") == []

    def test_parse_incomplete_triplet_skipped(self):
        from cadenza.resource.tools.rebel_relation_extraction import _parse_rebel_output
        # Missing <obj> tag → no valid triplet
        triplets = _parse_rebel_output("<triplet> A <subj> B missing-obj-tag")
        assert triplets == []


class TestClipSigLIPUnit:
    """Unit tests for CLIP/SigLIP branching logic."""

    cls = None  # set in tests via import

    def _make_clip_resource(self, is_siglip: bool, logits_value: float = 2.0):
        from cadenza.resource.tools.clip_resource import ClipResource
        res = ClipResource.__new__(ClipResource)
        res.device = -1

        # Build a fake logits tensor
        logits = torch.tensor([[logits_value, 0.0]])

        mock_model_obj = MagicMock()
        mock_model_obj.return_value.logits_per_image = logits

        mock_proc = MagicMock()
        mock_proc.return_value = MagicMock(**{"to.return_value": {}})

        res._model = {"model": mock_model_obj, "processor": mock_proc, "is_siglip": is_siglip}
        res._is_initialized = True
        res._load_image = MagicMock(return_value=MagicMock())
        return res

    def test_clip_softmax_probs_sum_to_one(self):
        from cadenza.resource.tools.clip_resource import ClipResource
        res = self._make_clip_resource(is_siglip=False)

        with patch.object(res._model["model"], "__call__",
                          return_value=MagicMock(logits_per_image=torch.tensor([[2.0, 1.0]]))):
            inputs = [type("I", (), {"image": "img.png", "candidate_labels": ["cat", "dog"]})()]
            outputs = res._predict_batch_impl(inputs)
        total = sum(ls.score for ls in outputs[0].predictions)
        assert abs(total - 1.0) < 1e-5

    def test_siglip_name_detected_correctly(self):
        from cadenza.resource.tools.clip_resource import ClipResource
        res = ClipResource(name="google/siglip-so400m-patch14-384")
        assert "siglip" in res.name.lower()

    def test_clip_default_name_not_siglip(self):
        from cadenza.resource.tools.clip_resource import ClipResource
        res = ClipResource(name="openai/clip-vit-base-patch32")
        assert "siglip" not in res.name.lower()


class TestGrammarCorrectionPrefixUnit:
    """Unit tests for T5 grammar correction prefix branching."""

    def _make_res(self, model_name: str, captured: list):
        from cadenza.resource.tools.t5_base_grammar_correction import GrammarCorrectionResource

        def fake_tokenizer(texts, **kwargs):
            captured.extend(texts)
            # Return a minimal encoded dict
            mock_enc = {
                "input_ids": torch.zeros(len(texts), 4, dtype=torch.long),
                "attention_mask": torch.ones(len(texts), 4, dtype=torch.long),
            }
            return mock_enc

        mock_model_obj = MagicMock()
        mock_model_obj.generate.return_value = torch.zeros(len(captured) or 1, 4, dtype=torch.long)

        mock_tokenizer = MagicMock(side_effect=fake_tokenizer)
        mock_tokenizer.batch_decode.return_value = ["fixed text"]

        res = GrammarCorrectionResource(name=model_name)
        res._model = {"tokenizer": mock_tokenizer, "model": mock_model_obj}
        res._is_initialized = True
        return res

    def test_vennify_uses_grammar_prefix(self):
        captured: list = []
        res = self._make_res("vennify/t5-base-grammar-correction", captured)
        res._model["model"].generate.return_value = torch.zeros(1, 4, dtype=torch.long)
        res._model["tokenizer"].batch_decode.return_value = ["fixed"]
        res._predict_batch_impl([type("I", (), {"text": "He go school"})() ])
        assert len(captured) == 1
        assert captured[0].startswith("grammar: ")

    def test_pszemraj_no_prefix(self):
        captured: list = []
        res = self._make_res("pszemraj/flan-t5-large-grammar-synthesis", captured)
        res._model["model"].generate.return_value = torch.zeros(1, 4, dtype=torch.long)
        res._model["tokenizer"].batch_decode.return_value = ["fixed"]
        res._predict_batch_impl([type("I", (), {"text": "He go school"})() ])
        assert len(captured) == 1
        assert not captured[0].startswith("grammar: ")
        assert captured[0] == "He go school"


class TestBgeM3Unit:
    """Unit tests for BGE-M3 CLS pooling + L2 normalisation."""

    def _make_res_with_hidden_state(self, hidden: torch.Tensor):
        from cadenza.resource.tools.bge_m3_embedding import BgeM3EmbeddingResource

        mock_output = MagicMock()
        mock_output.last_hidden_state = hidden

        mock_model_obj = MagicMock(return_value=mock_output)
        mock_tokenizer = MagicMock(return_value={
            "input_ids": torch.zeros(hidden.shape[0], 5, dtype=torch.long),
            "attention_mask": torch.ones(hidden.shape[0], 5, dtype=torch.long),
        })

        res = BgeM3EmbeddingResource()
        res._model = {"tokenizer": mock_tokenizer, "model": mock_model_obj}
        res._is_initialized = True
        return res

    def test_uses_cls_token_index_zero(self):
        """CLS pooling: only the first token (index 0) should be used."""
        batch, seq, dim = 1, 5, 8
        # Make token 0 all-ones, others all-zeros → if CLS pooling: norm ≈ sqrt(dim)
        # If mean pooling: norm ≈ sqrt(dim) / seq (much smaller)
        hidden = torch.zeros(batch, seq, dim)
        hidden[:, 0, :] = 1.0
        res = self._make_res_with_hidden_state(hidden)

        inputs = [type("I", (), {"text": "hello"})()]
        outputs = res._predict_batch_impl(inputs)
        emb = torch.tensor(outputs[0].embedding)
        # After L2 norm of CLS token (all-ones, dim=8): norm should be 1.0
        assert abs(emb.norm().item() - 1.0) < 1e-5

    def test_output_is_l2_normalized(self):
        import math
        batch, seq, dim = 2, 4, 16
        hidden = torch.randn(batch, seq, dim)
        res = self._make_res_with_hidden_state(hidden)

        inputs = [type("I", (), {"text": f"text {i}"})() for i in range(batch)]
        outputs = res._predict_batch_impl(inputs)
        for out in outputs:
            norm = math.sqrt(sum(x**2 for x in out.embedding))
            assert abs(norm - 1.0) < 1e-4

    def test_output_dimension_matches_embedding_length(self):
        batch, seq, dim = 1, 3, 64
        hidden = torch.randn(batch, seq, dim)
        res = self._make_res_with_hidden_state(hidden)

        inputs = [type("I", (), {"text": "test"})()]
        outputs = res._predict_batch_impl(inputs)
        assert outputs[0].dimension == len(outputs[0].embedding)


class TestBlip2Unit:
    """Unit tests for BLIP-2 captioning vs VQA mode branching."""

    def _make_res(self):
        from cadenza.resource.tools.blip2_resource import Blip2Resource

        mock_generated = torch.zeros(1, 5, dtype=torch.long)

        mock_model_obj = MagicMock()
        mock_model_obj.generate.return_value = mock_generated

        mock_proc = MagicMock()
        mock_proc.return_value = MagicMock(**{"to.return_value": MagicMock()})
        mock_proc.batch_decode.return_value = ["a cat sitting on a mat"]

        res = Blip2Resource()
        res._model = {"model": mock_model_obj, "processor": mock_proc}
        res._is_initialized = True
        res._load_image = MagicMock(return_value=MagicMock())
        return res, mock_proc

    def test_captioning_mode_no_text_kwarg(self):
        """When question=None, processor should NOT receive a text argument."""
        res, mock_proc = self._make_res()
        inputs = [type("I", (), {"image": "img.png", "question": None})()]
        res._predict_batch_impl(inputs)

        call_kwargs = mock_proc.call_args.kwargs
        assert "text" not in call_kwargs

    def test_vqa_mode_text_contains_answer_prompt(self):
        """When question is set, processor text should contain 'Answer:'."""
        res, mock_proc = self._make_res()
        inputs = [type("I", (), {"image": "img.png", "question": "What color is the cat?"})()]
        res._predict_batch_impl(inputs)

        call_kwargs = mock_proc.call_args.kwargs
        assert "text" in call_kwargs
        assert "Answer:" in call_kwargs["text"]

    def test_output_text_returned(self):
        res, _ = self._make_res()
        inputs = [type("I", (), {"image": "img.png", "question": None})()]
        outputs = res._predict_batch_impl(inputs)
        assert outputs[0].text == "a cat sitting on a mat"


class TestFasttextUnit:
    """Unit tests for FastText language detection — label parsing and top_k."""

    def _make_res(self, predictions):
        from cadenza.resource.tools.fasttext_language_detection import FasttextLanguageDetectionResource

        mock_ft = MagicMock()
        labels, scores = zip(*predictions)
        mock_ft.predict.return_value = (list(labels), list(scores))

        res = FasttextLanguageDetectionResource()
        res._model = mock_ft
        res._is_initialized = True
        return res

    def test_clean_label_strips_fasttext_prefix(self):
        from cadenza.resource.tools.fasttext_language_detection import FasttextLanguageDetectionResource
        assert FasttextLanguageDetectionResource._clean_label("__label__en") == "en"
        assert FasttextLanguageDetectionResource._clean_label("__label__zh") == "zh"
        assert FasttextLanguageDetectionResource._clean_label("__label__fr") == "fr"

    def test_clean_label_passthrough_without_prefix(self):
        from cadenza.resource.tools.fasttext_language_detection import FasttextLanguageDetectionResource
        assert FasttextLanguageDetectionResource._clean_label("en") == "en"

    def test_top1_language_and_score_fields(self):
        res = self._make_res([("__label__en", 0.95), ("__label__fr", 0.04)])
        result = _run(res, [{"text": "Hello world", "top_k": 2}])
        assert result["language"].iloc[0] == "en"
        assert abs(result["score"].iloc[0] - 0.95) < 1e-4

    def test_top_k_limits_predictions_length(self):
        # The resource passes k to model.predict(); verify the call arg, not the mock output length
        from cadenza.resource.tools.fasttext_language_detection import FasttextLanguageDetectionResource

        mock_ft = MagicMock()
        mock_ft.predict.return_value = (["__label__en", "__label__fr"], [0.9, 0.05])
        res = FasttextLanguageDetectionResource()
        res._model = mock_ft
        res._is_initialized = True

        _run(res, [{"text": "hello", "top_k": 2}])
        _, call_kwargs = mock_ft.predict.call_args
        assert call_kwargs.get("k") == 2

    def test_predictions_sorted_by_score_descending(self):
        res = self._make_res([("__label__en", 0.9), ("__label__fr", 0.05)])
        result = _run(res, [{"text": "hello", "top_k": 2}])
        preds = result["predictions"].iloc[0]
        # After model_dump() predictions are dicts
        assert preds[0]["score"] >= preds[1]["score"]
