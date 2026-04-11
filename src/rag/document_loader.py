"""
Document Loader & Chunker for Rule-Mitra RAG
Loads policy documents from local files or S3, splits into chunks for embedding.
"""

import os
import json
import logging
from pathlib import Path

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

logger = logging.getLogger(__name__)


class Document:
    """Simple document container with content and metadata."""

    def __init__(self, content: str, metadata: dict = None):
        self.content = content
        self.metadata = metadata or {}

    def __repr__(self):
        src = self.metadata.get("source", "unknown")
        return f"Document(source={src}, length={len(self.content)})"


def load_from_intents(intents_path: str = "data/intents.json") -> list[Document]:
    """
    Convert intents.json into documents for RAG.
    Each intent becomes a document with tag, patterns, and responses.
    """
    with open(intents_path, "r", encoding="utf-8") as f:
        intents = json.load(f)

    documents = []
    for intent in intents["intents"]:
        tag = intent["tag"]
        if tag == "unknown":
            continue

        # Create a rich document from each intent
        patterns = ", ".join(intent.get("patterns", []))
        responses = "\n".join(intent.get("responses", []))

        content = (
            f"Gujarat Government Scheme: {tag.replace('_', ' ').title()}\n\n"
            f"Related queries: {patterns}\n\n"
            f"Details:\n{responses}"
        )

        documents.append(Document(
            content=content,
            metadata={
                "source": "intents.json",
                "tag": tag,
                "type": "intent",
            },
        ))

    logger.info(f"Loaded {len(documents)} documents from intents.json")
    return documents


def load_from_directory(docs_dir: str = "data/documents") -> list[Document]:
    """Load all .txt and .md documents from a local directory."""
    documents = []
    docs_path = Path(docs_dir)

    if not docs_path.exists():
        logger.warning(f"Documents directory not found: {docs_dir}")
        return documents

    for file_path in docs_path.rglob("*"):
        if file_path.is_file() and file_path.suffix in (".txt", ".md"):
            try:
                content = file_path.read_text(encoding="utf-8")
                documents.append(Document(
                    content=content,
                    metadata={
                        "source": str(file_path),
                        "filename": file_path.name,
                        "type": "document",
                    },
                ))
            except Exception as e:
                logger.error(f"Failed to load {file_path}: {e}")

    logger.info(f"Loaded {len(documents)} documents from {docs_dir}")
    return documents


def chunk_documents(
    documents: list[Document],
    chunk_size: int = None,
    chunk_overlap: int = None,
) -> list[Document]:
    """
    Split documents into smaller chunks for embedding.
    Preserves metadata from parent document.
    """
    chunk_size = chunk_size or int(os.getenv("RAG_CHUNK_SIZE", "500"))
    chunk_overlap = chunk_overlap or int(os.getenv("RAG_CHUNK_OVERLAP", "50"))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    for doc in documents:
        text_chunks = splitter.split_text(doc.content)
        for i, chunk_text in enumerate(text_chunks):
            chunks.append(Document(
                content=chunk_text,
                metadata={
                    **doc.metadata,
                    "chunk_index": i,
                    "total_chunks": len(text_chunks),
                },
            ))

    logger.info(
        f"Chunked {len(documents)} documents into {len(chunks)} chunks "
        f"(size={chunk_size}, overlap={chunk_overlap})"
    )
    return chunks


def load_all_documents() -> list[Document]:
    """Load documents from all sources (intents + local documents directory)."""
    all_docs = []

    # Load from intents.json (always available)
    intents_path = os.getenv("INTENTS_PATH", "data/intents.json")
    if os.path.exists(intents_path):
        all_docs.extend(load_from_intents(intents_path))

    # Load from documents directory
    all_docs.extend(load_from_directory("data/documents"))

    logger.info(f"Total documents loaded from all sources: {len(all_docs)}")
    return all_docs


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    docs = load_all_documents()
    chunks = chunk_documents(docs)
    print(f"\n=== Document Loading Complete ===")
    print(f"  Documents: {len(docs)}")
    print(f"  Chunks: {len(chunks)}")
    for chunk in chunks[:3]:
        print(f"\n  --- Chunk ---")
        print(f"  Source: {chunk.metadata.get('source')}")
        print(f"  Content: {chunk.content[:150]}...")
