"""
Embeddings Module for Rule-Mitra RAG
Uses sentence-transformers for local embedding generation (no API key needed).
"""

from __future__ import annotations

import os
import logging
from typing import TYPE_CHECKING

import numpy as np
from dotenv import load_dotenv
if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

load_dotenv()

logger = logging.getLogger(__name__)

# Singleton to avoid reloading the model
_model_cache = {}


def get_embedding_model(model_name: str = None) -> SentenceTransformer:
    """Load and cache the sentence-transformer model."""
    model_name = model_name or os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

    if model_name not in _model_cache:
        from sentence_transformers import SentenceTransformer

        logger.info(f"Loading embedding model: {model_name}")
        _model_cache[model_name] = SentenceTransformer(model_name)
        logger.info(f"Embedding model loaded (dim={_model_cache[model_name].get_sentence_embedding_dimension()})")

    return _model_cache[model_name]


def embed_texts(texts: list[str], model_name: str = None) -> np.ndarray:
    """
    Generate embeddings for a list of texts.
    Returns numpy array of shape (num_texts, embedding_dim).
    """
    model = get_embedding_model(model_name)
    embeddings = model.encode(
        texts,
        show_progress_bar=len(texts) > 10,
        convert_to_numpy=True,
        normalize_embeddings=True,  # L2 normalize for cosine similarity
    )
    logger.info(f"Generated embeddings for {len(texts)} texts, shape: {embeddings.shape}")
    return embeddings


def embed_query(query: str, model_name: str = None) -> np.ndarray:
    """Generate embedding for a single query string."""
    model = get_embedding_model(model_name)
    embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return embedding[0]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    test_texts = [
        "Vahli Dikri Yojana provides financial assistance to girl children",
        "Namo Lakshmi scholarship for girls in class 9 to 12",
        "Farmer accident insurance scheme in Gujarat",
    ]
    embeddings = embed_texts(test_texts)
    print(f"\n=== Embedding Test ===")
    print(f"  Texts: {len(test_texts)}")
    print(f"  Embedding shape: {embeddings.shape}")
    print(f"  Embedding dim: {embeddings.shape[1]}")

    # Test similarity
    from numpy.linalg import norm
    sim = np.dot(embeddings[0], embeddings[1])
    print(f"  Similarity (girls schemes): {sim:.4f}")
    sim2 = np.dot(embeddings[0], embeddings[2])
    print(f"  Similarity (girls vs farmer): {sim2:.4f}")
