"""
Data Pipeline for Rule-Mitra Chatbot
Handles: loading, tokenizing, stemming, Bag-of-Words vectorization
DVC stage: dvc run -n preprocess python src/data_pipeline.py
"""

import json
import pickle
import logging
import os
import numpy as np
from nltk.stem.porter import PorterStemmer
import nltk

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

stemmer = PorterStemmer()


# ---------- Core NLP helpers ----------

def tokenize(sentence: str) -> list[str]:
    """Split sentence into word tokens."""
    return nltk.word_tokenize(sentence.lower())


def stem(word: str) -> str:
    """Reduce word to its root form."""
    return stemmer.stem(word.lower())


def bag_of_words(tokenized_sentence: list[str], vocab: list[str]) -> np.ndarray:
    """
    Convert tokenized sentence to BoW vector.
    Returns 1 for words present in vocab, 0 otherwise.
    """
    stemmed = [stem(w) for w in tokenized_sentence]
    bow = np.zeros(len(vocab), dtype=np.float32)
    for idx, word in enumerate(vocab):
        if word in stemmed:
            bow[idx] = 1.0
    return bow


# ---------- Pipeline ----------

def run_pipeline(
    intents_path: str = "data/intents.json",
    output_path: str = "data/processed_data.pkl",
) -> dict:
    logger.info("Starting data pipeline...")

    # 1. Load intents
    with open(intents_path, "r") as f:
        intents = json.load(f)
    logger.info(f"Loaded {len(intents['intents'])} intent tags")

    # 2. Extract patterns + labels
    all_words = []
    tags = []
    xy_pairs = []  # (tokenized_pattern, tag)

    for intent in intents["intents"]:
        tag = intent["tag"]
        if tag not in tags:
            tags.append(tag)
        for pattern in intent["patterns"]:
            tokens = tokenize(pattern)
            all_words.extend(tokens)
            xy_pairs.append((tokens, tag))

    logger.info(f"Found {len(tags)} unique tags, {len(xy_pairs)} training patterns")

    # 3. Stem + deduplicate vocabulary (ignore punctuation)
    ignore_chars = set(["?", "!", ".", ",", "'", "-"])
    vocab = sorted(set(
        stem(w) for w in all_words if w not in ignore_chars
    ))
    logger.info(f"Vocabulary size: {len(vocab)} stemmed words")

    # 4. Build training data
    X_train = []
    y_train = []

    for (tokens, tag) in xy_pairs:
        bow = bag_of_words(tokens, vocab)
        X_train.append(bow)
        y_train.append(tags.index(tag))

    X_train = np.array(X_train)
    y_train = np.array(y_train)
    logger.info(f"Training set shape: X={X_train.shape}, y={y_train.shape}")

    # 5. Save processed data
    processed = {
        "X_train": X_train,
        "y_train": y_train,
        "vocab": vocab,
        "tags": tags,
        "intents": intents,
    }
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump(processed, f)

    logger.info(f"Processed data saved to: {output_path}")

    # 6. Log summary stats (picked up by MLflow in train.py)
    stats = {
        "num_intents": len(tags),
        "num_patterns": len(xy_pairs),
        "vocab_size": len(vocab),
        "X_shape": list(X_train.shape),
    }
    logger.info(f"Pipeline stats: {stats}")
    return stats


if __name__ == "__main__":
    stats = run_pipeline()
    print("\n=== Pipeline Complete ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")
