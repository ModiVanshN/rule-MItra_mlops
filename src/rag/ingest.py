"""
Document Ingestion CLI for Rule-Mitra RAG
Run this script to build/rebuild the vector store from all available documents.

Usage:
    python -m src.rag.ingest                  # Build from local docs
    python -m src.rag.ingest --from-s3        # Download from S3 first, then build
    python -m src.rag.ingest --rebuild        # Force rebuild even if store exists
"""

import argparse
import logging
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Rule-Mitra RAG Document Ingestion")
    parser.add_argument(
        "--from-s3",
        action="store_true",
        help="Download documents from S3 before building vector store",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force rebuild vector store even if it exists",
    )
    parser.add_argument(
        "--upload-s3",
        action="store_true",
        help="Upload local documents to S3 after ingestion",
    )
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  Rule-Mitra RAG -- Document Ingestion")
    print("=" * 60)

    # Step 1: Download from S3 if requested
    if args.from_s3:
        print("\n[DOWNLOAD] Downloading documents from S3...")
        try:
            from src.s3_client import download_documents, download_intents
            download_intents()
            count = download_documents()
            print(f"   Downloaded {count} documents from S3")
        except Exception as e:
            logger.error(f"S3 download failed: {e}")
            print(f"   [WARN] S3 download failed: {e}")
            print("   Continuing with local documents...")

    # Step 2: Build vector store
    print("\n[BUILD] Building vector store...")
    from src.rag.rag_engine import RAGEngine

    engine = RAGEngine()
    success = engine.initialize(force_rebuild=args.rebuild)

    if not success:
        print("\n[FAIL] Failed to build vector store!")
        sys.exit(1)

    # Step 3: Display stats
    stats = engine.stats
    print(f"\n[OK] Vector Store Built Successfully!")
    print(f"   Vectors: {stats['vector_count']}")
    print(f"   Documents: {stats['document_count']}")
    print(f"   Store path: {stats['store_path']}")

    # Step 4: Upload to S3 if requested
    if args.upload_s3:
        print("\n[UPLOAD] Uploading documents to S3...")
        try:
            from src.s3_client import upload_documents
            count = upload_documents()
            print(f"   Uploaded {count} documents to S3")
        except Exception as e:
            logger.error(f"S3 upload failed: {e}")
            print(f"   [WARN] S3 upload failed: {e}")

    # Step 5: Test search
    print("\n[SEARCH] Running test search...")
    test_query = "What schemes are available for girls in Gujarat?"
    results = engine.search_only(test_query, top_k=3)
    print(f"   Query: '{test_query}'")
    print(f"   Results: {len(results)}")
    for i, r in enumerate(results, 1):
        print(f"   [{i}] Score: {r['score']:.4f} | {r['content'][:80]}...")

    print("\n" + "=" * 60)
    print("  Ingestion Complete! RAG is ready.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
