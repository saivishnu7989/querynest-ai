import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.vectorstore.faiss_store import FAISSVectorStore


class TestFAISSPersistence(unittest.TestCase):

    def setUp(self):
        self.store = FAISSVectorStore(dimension=3)

        self.chunks = [
            {
                "text": "Machine learning uses algorithms to learn patterns.",
                "metadata": {
                    "source": "ml.pdf",
                    "page_number": 1,
                    "chunk_index": 0,
                },
                "embedding": np.array([1.0, 0.0, 0.0]),
            },
            {
                "text": "Deep learning uses neural networks.",
                "metadata": {
                    "source": "dl.pdf",
                    "page_number": 2,
                    "chunk_index": 1,
                },
                "embedding": np.array([0.0, 1.0, 0.0]),
            },
        ]

        self.store.add_embeddings(self.chunks)
        self.temp_dir = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_save_creates_files(self):
        self.store.save(self.directory)

        self.assertTrue((self.directory / "index.faiss").exists())
        self.assertTrue((self.directory / "metadata.json").exists())

    def test_load_restores_dimension(self):
        self.store.save(self.directory)

        loaded_store = FAISSVectorStore.load(self.directory)

        self.assertEqual(loaded_store.dimension, 3)

    def test_load_preserves_metadata(self):
        self.store.save(self.directory)

        loaded_store = FAISSVectorStore.load(self.directory)

        self.assertEqual(len(loaded_store.chunks), 2)
        self.assertEqual(
            loaded_store.chunks[0]["metadata"]["source"],
            "ml.pdf",
        )
        self.assertEqual(
            loaded_store.chunks[1]["metadata"]["page_number"],
            2,
        )

    def test_embeddings_not_saved_in_metadata_json(self):
        self.store.save(self.directory)

        metadata_path = self.directory / "metadata.json"

        with metadata_path.open("r", encoding="utf-8") as file:
            metadata = json.load(file)

        for chunk in metadata["chunks"]:
            self.assertNotIn("embedding", chunk)

    def test_search_works_after_loading(self):
        self.store.save(self.directory)

        loaded_store = FAISSVectorStore.load(self.directory)

        query = np.array([1.0, 0.0, 0.0], dtype=np.float32)

        results = loaded_store.search(query, top_k=2)

        self.assertEqual(len(results), 2)
        self.assertEqual(
            results[0]["text"],
            "Machine learning uses algorithms to learn patterns.",
        )
        self.assertAlmostEqual(
            results[0]["similarity_score"],
            1.0,
            places=5,
        )

    def test_load_missing_index_file(self):
        with self.assertRaises(FileNotFoundError):
            FAISSVectorStore.load(self.directory)

    def test_load_mismatched_metadata_count(self):
        self.store.save(self.directory)

        metadata_path = self.directory / "metadata.json"

        with metadata_path.open("r", encoding="utf-8") as file:
            metadata = json.load(file)

        metadata["chunks"].pop()

        with metadata_path.open("w", encoding="utf-8") as file:
            json.dump(metadata, file)

        with self.assertRaises(ValueError):
            FAISSVectorStore.load(self.directory)

    def test_save_and_load_empty_index(self):
        empty_store = FAISSVectorStore(dimension=3)

        empty_store.save(self.directory)

        loaded_store = FAISSVectorStore.load(self.directory)

        self.assertEqual(loaded_store.dimension, 3)
        self.assertEqual(loaded_store.index.ntotal, 0)
        self.assertEqual(loaded_store.chunks, [])


if __name__ == "__main__":
    unittest.main()
