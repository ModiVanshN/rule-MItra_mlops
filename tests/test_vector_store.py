"""Regression tests for FAISS persistence, using synthetic vectors."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import faiss
import numpy as np

from src.rag.document_loader import Document
from src.rag.vector_store import VectorStore


class TestVectorStorePersistence(unittest.TestCase):
    def setUp(self):
        self.temp_dir = TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.path = Path(self.temp_dir.name)
        self.store = VectorStore(str(self.path))
        self.docs = [
            Document("first", {"source": "a.txt"}),
            Document("second", {"source": "b.txt"}),
        ]
        vectors = np.array([[1, 0], [0, 1]], dtype=np.float32)
        with patch("src.rag.vector_store.embed_texts", return_value=vectors):
            self.store.build(self.docs)
        self.store.save()

    def write_metadata(self, metadata):
        (self.path / "metadata.json").write_text(
            json.dumps(metadata), encoding="utf-8"
        )

    def assert_invalid(self):
        # Exercise a fresh instance and a previously loaded instance.
        for store in (VectorStore(str(self.path)), self.store):
            self.assertFalse(store.load())
            self.assertFalse(store.is_ready)
            self.assertIsNone(store.index)
            self.assertEqual(store.documents, [])
            self.assertEqual(store.search("query"), [])

    def test_roundtrip_and_search(self):
        restored = VectorStore(str(self.path))
        self.assertTrue(restored.load())
        self.assertTrue(restored.is_ready)
        with patch("src.rag.vector_store.embed_query",
                   return_value=np.array([0, 1], dtype=np.float32)):
            results = restored.search("query", top_k=2)
        self.assertEqual([r["content"] for r in results], ["second", "first"])
        self.assertEqual(results[0]["metadata"], {"source": "b.txt"})
        self.assertAlmostEqual(results[0]["score"], 1.0)

    def test_missing_metadata_rejected(self):
        (self.path / "metadata.json").unlink()
        self.assert_invalid()

    def test_corrupt_metadata_rejected(self):
        (self.path / "metadata.json").write_text("{broken", encoding="utf-8")
        self.assert_invalid()

    def test_metadata_count_mismatch_rejected(self):
        self.write_metadata(self.store.documents[:1])
        self.assert_invalid()

    def test_extra_metadata_rejected(self):
        self.write_metadata(self.store.documents + self.store.documents[:1])
        self.assert_invalid()

    def test_invalid_metadata_schema_rejected(self):
        self.write_metadata([{"content": "first"}, {"content": "second", "metadata": {}}])
        self.assert_invalid()

    def test_invalid_metadata_root_rejected(self):
        self.write_metadata({"documents": self.store.documents})
        self.assert_invalid()

    def test_empty_index_rejected(self):
        faiss.write_index(faiss.IndexFlatIP(2), str(self.path / "faiss.index"))
        self.write_metadata([])
        self.assert_invalid()

    def test_corrupt_index_rejected(self):
        (self.path / "faiss.index").write_bytes(b"invalid index")
        self.assert_invalid()


if __name__ == "__main__":
    unittest.main()
