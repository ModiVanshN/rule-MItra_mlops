"""
FAISS Vector Store for Rule-Mitra RAG
Stores document embeddings and performs similarity search.
Persists to disk for fast startup.
"""

import os
import json
import logging

import numpy as np
import faiss
from dotenv import load_dotenv

from src.rag.embeddings import embed_texts, embed_query
from src.rag.document_loader import Document

load_dotenv()

logger = logging.getLogger(__name__)


class VectorStore:
    """FAISS-based vector store with metadata persistence."""

    def __init__(self, store_path: str = None):
        self.store_path = store_path or os.getenv("VECTOR_STORE_PATH", "data/vector_store")
        self.index = None
        self.documents: list[dict] = []  # metadata + content for each vector
        self._index_path = os.path.join(self.store_path, "faiss.index")
        self._meta_path = os.path.join(self.store_path, "metadata.json")

    def build(self, documents: list[Document]) -> int:
        """
        Build the vector store from a list of documents.
        Embeds all documents and creates a FAISS index.
        Returns the number of vectors stored.
        """
        if not documents:
            logger.warning("No documents provided to build vector store")
            return 0

        texts = [doc.content for doc in documents]
        logger.info(f"Embedding {len(texts)} document chunks...")
        embeddings = embed_texts(texts)

        # Create FAISS index (Inner Product for normalized vectors = cosine similarity)
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings.astype(np.float32))

        # Store document metadata + content
        self.documents = [
            {"content": doc.content, "metadata": doc.metadata}
            for doc in documents
        ]

        logger.info(
            f"Vector store built: {self.index.ntotal} vectors, "
            f"dimension={dimension}"
        )
        return self.index.ntotal

    def save(self) -> None:
        """Persist vector store to disk."""
        if self.index is None:
            logger.warning("No index to save")
            return

        os.makedirs(self.store_path, exist_ok=True)

        # Save FAISS index
        faiss.write_index(self.index, self._index_path)

        # Save metadata
        with open(self._meta_path, "w", encoding="utf-8") as f:
            json.dump(self.documents, f, ensure_ascii=False, indent=2)

        logger.info(f"Vector store saved to {self.store_path}")

    def load(self) -> bool:
        """Load a non-empty, structurally consistent store or return False.

        Clear previous state on failure so callers cannot search a partially
        loaded or stale index after an unsuccessful refresh.
        """
        self.index = None
        self.documents = []
        if not os.path.exists(self._index_path) or not os.path.exists(self._meta_path):
            logger.warning(f"Vector store not found at {self.store_path}")
            return False

        try:
            index = faiss.read_index(self._index_path)
            with open(self._meta_path, "r", encoding="utf-8") as f:
                documents = json.load(f)

            if index.ntotal == 0:
                raise ValueError("FAISS index contains no vectors")
            if not isinstance(documents, list) or len(documents) != index.ntotal:
                raise ValueError("Metadata must contain one document per FAISS vector")
            for doc in documents:
                if (
                    not isinstance(doc, dict)
                    or not isinstance(doc.get("content"), str)
                    or not isinstance(doc.get("metadata"), dict)
                ):
                    raise ValueError("Invalid document metadata record")

            self.index = index
            self.documents = documents
            logger.info(
                f"Vector store loaded: {self.index.ntotal} vectors, "
                f"{len(self.documents)} documents"
            )
            return True
        except Exception as e:
            logger.error(f"Failed to load vector store: {e}")
            return False

    def search(self, query: str, top_k: int = None) -> list[dict]:
        """
        Search the vector store for the most relevant documents.
        Returns list of dicts with: content, metadata, score.
        """
        if not self.is_ready:
            logger.warning("Vector store is empty or not loaded")
            return []

        top_k = top_k or int(os.getenv("RAG_TOP_K", "3"))
        top_k = min(top_k, self.index.ntotal)

        query_embedding = embed_query(query)
        query_vector = np.array([query_embedding], dtype=np.float32)

        scores, indices = self.index.search(query_vector, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.documents):
                continue
            doc = self.documents[idx]
            results.append({
                "content": doc["content"],
                "metadata": doc["metadata"],
                "score": float(score),
            })

        logger.info(
            f"Search for '{query[:50]}...' returned {len(results)} results "
            f"(top score: {results[0]['score']:.4f})" if results else
            f"Search for '{query[:50]}...' returned 0 results"
        )
        return results

    @property
    def is_ready(self) -> bool:
        """Check if the vector store is loaded and has documents."""
        return (
            self.index is not None
            and self.index.ntotal > 0
            and self.index.ntotal == len(self.documents)
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from src.rag.document_loader import load_all_documents, chunk_documents

    # Build from all available documents
    docs = load_all_documents()
    chunks = chunk_documents(docs)

    store = VectorStore()
    count = store.build(chunks)
    store.save()

    print(f"\n=== Vector Store Built ===")
    print(f"  Documents: {len(docs)}")
    print(f"  Chunks: {len(chunks)}")
    print(f"  Vectors: {count}")

    # Test search
    results = store.search("girl child scheme Gujarat")
    print(f"\n=== Search Test: 'girl child scheme Gujarat' ===")
    for i, r in enumerate(results):
        print(f"  [{i+1}] Score: {r['score']:.4f} | Source: {r['metadata'].get('source')}")
        print(f"      {r['content'][:100]}...")
