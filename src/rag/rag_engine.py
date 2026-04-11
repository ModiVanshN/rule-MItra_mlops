"""
RAG Engine for Rule-Mitra
Orchestrates: Document Loading → Embedding → Retrieval → LLM Generation
This is the main entry point for RAG operations.
"""

import os
import logging
import time

from dotenv import load_dotenv

from src.rag.document_loader import load_all_documents, chunk_documents
from src.rag.vector_store import VectorStore
from src.rag.llm_client import generate

load_dotenv()

logger = logging.getLogger(__name__)


class RAGEngine:
    """
    Retrieval Augmented Generation engine for Rule-Mitra.

    Usage:
        engine = RAGEngine()
        engine.initialize()  # loads or builds vector store
        result = engine.query("What is Vahli Dikri?")
    """

    def __init__(self):
        self.vector_store = VectorStore()
        self.is_initialized = False

    def initialize(self, force_rebuild: bool = False) -> bool:
        """
        Initialize the RAG engine.
        Tries to load existing vector store from disk.
        If not found or force_rebuild=True, builds from scratch.
        """
        if not force_rebuild and self.vector_store.load():
            self.is_initialized = True
            logger.info("RAG engine initialized from existing vector store")
            return True

        # Build from scratch
        logger.info("Building vector store from scratch...")
        return self.rebuild()

    def rebuild(self) -> bool:
        """Rebuild the vector store from all available documents."""
        try:
            docs = load_all_documents()
            if not docs:
                logger.error("No documents found to build RAG index")
                return False

            chunks = chunk_documents(docs)
            count = self.vector_store.build(chunks)
            self.vector_store.save()

            self.is_initialized = True
            logger.info(f"RAG engine rebuilt: {count} vectors from {len(docs)} documents")
            return True

        except Exception as e:
            logger.error(f"Failed to rebuild RAG engine: {e}")
            return False

    def query(self, question: str, top_k: int = None) -> dict:
        """
        Run a full RAG query: retrieve relevant docs + generate answer.

        Returns dict with:
            - answer: LLM-generated response
            - sources: list of retrieved document chunks with scores
            - provider: which LLM was used
            - model: which model was used
            - latency_ms: total time taken
        """
        if not self.is_initialized:
            return {
                "answer": "RAG engine is not initialized. Please wait for startup to complete.",
                "sources": [],
                "provider": "none",
                "model": "none",
                "latency_ms": 0,
            }

        start_time = time.time()

        # 1. Retrieve relevant documents
        top_k = top_k or int(os.getenv("RAG_TOP_K", "3"))
        results = self.vector_store.search(question, top_k=top_k)

        if not results:
            return {
                "answer": "I couldn't find relevant information in my knowledge base. Try asking about specific Gujarat government schemes.",
                "sources": [],
                "provider": "none",
                "model": "none",
                "latency_ms": round((time.time() - start_time) * 1000, 2),
            }

        # 2. Generate answer using LLM with retrieved context
        llm_result = generate(question, results)

        latency_ms = round((time.time() - start_time) * 1000, 2)

        return {
            "answer": llm_result["answer"],
            "sources": [
                {
                    "content": r["content"][:200] + "..." if len(r["content"]) > 200 else r["content"],
                    "score": r["score"],
                    "source": r["metadata"].get("source", "unknown"),
                    "tag": r["metadata"].get("tag", ""),
                }
                for r in results
            ],
            "provider": llm_result["provider"],
            "model": llm_result["model"],
            "latency_ms": latency_ms,
        }

    def search_only(self, question: str, top_k: int = 5) -> list[dict]:
        """
        Search without LLM generation (retrieval only).
        Useful for debugging or when you just need relevant documents.
        """
        if not self.is_initialized:
            return []
        return self.vector_store.search(question, top_k=top_k)

    @property
    def stats(self) -> dict:
        """Return stats about the RAG engine."""
        return {
            "initialized": self.is_initialized,
            "vector_count": self.vector_store.index.ntotal if self.vector_store.is_ready else 0,
            "document_count": len(self.vector_store.documents) if self.vector_store.documents else 0,
            "store_path": self.vector_store.store_path,
        }


# ── Singleton instance for the application ──────────────────────────────────

_engine_instance = None


def get_rag_engine() -> RAGEngine:
    """Get or create the singleton RAG engine instance."""
    global _engine_instance
    if _engine_instance is None:
        _engine_instance = RAGEngine()
    return _engine_instance


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    engine = RAGEngine()
    engine.initialize()

    print(f"\n=== RAG Engine Stats ===")
    for k, v in engine.stats.items():
        print(f"  {k}: {v}")

    # Test query
    result = engine.query("What schemes are available for girl students in Gujarat?")
    print(f"\n=== RAG Query Test ===")
    print(f"  Provider: {result['provider']}")
    print(f"  Model: {result['model']}")
    print(f"  Latency: {result['latency_ms']}ms")
    print(f"  Sources: {len(result['sources'])}")
    print(f"\n  Answer:\n{result['answer']}")
