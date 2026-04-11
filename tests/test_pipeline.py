"""
Unit Tests for Rule-Mitra Chatbot
Run: pytest tests/ -v
"""

import pytest
import numpy as np
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.data_pipeline import tokenize, stem, bag_of_words


# ── Data Pipeline Tests ──────────────────────────────────────────────────────

class TestTokenize:
    def test_basic_tokenization(self):
        tokens = tokenize("Hello how are you")
        assert isinstance(tokens, list)
        assert "hello" in tokens
        assert "how" in tokens

    def test_lowercase(self):
        tokens = tokenize("Namo LAKSHMI Yojana")
        assert all(t == t.lower() for t in tokens)

    def test_empty_string(self):
        tokens = tokenize("")
        assert tokens == []

    def test_special_characters(self):
        tokens = tokenize("What is Vahli Dikri?")
        assert "vahli" in tokens
        assert "dikri" in tokens


class TestStem:
    def test_stemming_running(self):
        assert stem("running") == stem("runs")

    def test_stemming_farming(self):
        result = stem("farming")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_stem_lowercase(self):
        assert stem("Gujarat") == stem("gujarat")


class TestBagOfWords:
    def test_bow_shape(self):
        vocab = ["hello", "namo", "scheme", "gujarat"]
        tokens = ["hello", "gujarat"]
        bow = bag_of_words(tokens, vocab)
        assert bow.shape == (4,)

    def test_bow_values(self):
        vocab = ["hello", "namo", "scheme"]
        tokens = ["hello", "scheme"]
        bow = bag_of_words(tokens, vocab)
        assert bow[0] == 1.0   # hello present
        assert bow[1] == 0.0   # namo not present
        assert bow[2] == 1.0   # scheme present

    def test_bow_unknown_word(self):
        vocab = ["hello", "scheme"]
        tokens = ["unknownword"]
        bow = bag_of_words(tokens, vocab)
        assert all(v == 0.0 for v in bow)

    def test_bow_dtype(self):
        vocab = ["hello"]
        bow = bag_of_words(["hello"], vocab)
        assert bow.dtype == np.float32


# ── Intents JSON Tests ───────────────────────────────────────────────────────

class TestIntentsJSON:
    @pytest.fixture
    def intents(self):
        with open("data/intents.json") as f:
            return json.load(f)

    def test_intents_structure(self, intents):
        assert "intents" in intents
        assert isinstance(intents["intents"], list)

    def test_each_intent_has_required_fields(self, intents):
        for intent in intents["intents"]:
            assert "tag" in intent, f"Missing 'tag' in intent: {intent}"
            assert "patterns" in intent, f"Missing 'patterns' in {intent['tag']}"
            assert "responses" in intent, f"Missing 'responses' in {intent['tag']}"

    def test_each_intent_has_responses(self, intents):
        for intent in intents["intents"]:
            if intent["tag"] != "unknown":
                assert len(intent["responses"]) > 0, \
                    f"No responses for tag: {intent['tag']}"

    def test_tags_are_unique(self, intents):
        tags = [i["tag"] for i in intents["intents"]]
        assert len(tags) == len(set(tags)), "Duplicate tags found!"

    def test_known_schemes_present(self, intents):
        tags = [i["tag"] for i in intents["intents"]]
        required = [
            "namo_lakshmi", "vahli_dikri", "jan_rakshak",
            "ganga_swaroopa", "namo_shri", "greeting", "goodbye"
        ]
        for tag in required:
            assert tag in tags, f"Expected tag '{tag}' not found in intents!"
