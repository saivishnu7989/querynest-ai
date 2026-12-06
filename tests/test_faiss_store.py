import unittest
import numpy as np

from src.vectorstore.faiss_store import FAISSVectorStore


class TestFAISSVectorStore(unittest.TestCase):

    def setUp(self):
        self.store = FAISSVectorStore(dimension=3)

        self.chunks = [
            {
                "text": "Electricity consumption forecasting",
                "source": "energy.pdf",
                "page_number": 1,
                "chunk_index": 0,
                "embedding": np.array([1.0, 0.0, 0.0]),
            },
            {
                "text": "Machine learning for power prediction",
                "source": "energy.pdf",
                "page_number": 2,
                "chunk_index": 1,
                "embedding": np.array([0.9, 0.1, 0.0]),
            },
            {
                "text": "History of ancient civilizations",
                "source": "history.pdf",
                "page_number": 1,
                "chunk_index": 0,
                "embedding": np.array([0.0, 0.0, 1.0]),
            },
        ]

    def test_initialization(self):
        self.assertEqual(self.store.dimension, 3)
        self.assertEqual(self.store.index.ntotal, 0)

    def test_invalid_dimension(self):
        with self.assertRaises(ValueError):
            FAISSVectorStore(dimension=0)

    def test_add_embeddings(self):
        self.store.add_embeddings(self.chunks)

        self.assertEqual(self.store.index.ntotal, 3)
        self.assertEqual(len(self.store.chunks), 3)

    def test_search_returns_top_results(self):
        self.store.add_embeddings(self.chunks)

        query = np.array([1.0, 0.0, 0.0])

        results = self.store.search(query, top_k=2)

        self.assertEqual(len(results), 2)
        self.assertEqual(
            results[0]["text"],
            "Electricity consumption forecasting",
        )
        self.assertGreaterEqual(
            results[0]["similarity_score"],
            results[1]["similarity_score"],
        )

    def test_metadata_preservation(self):
        self.store.add_embeddings(self.chunks)

        results = self.store.search(
            np.array([1.0, 0.0, 0.0]),
            top_k=1,
        )

        self.assertEqual(results[0]["source"], "energy.pdf")
        self.assertEqual(results[0]["page_number"], 1)
        self.assertEqual(results[0]["chunk_index"], 0)

    def test_search_empty_index(self):
        results = self.store.search(np.array([1.0, 0.0, 0.0]))

        self.assertEqual(results, [])

    def test_top_k_larger_than_index(self):
        self.store.add_embeddings(self.chunks)

        results = self.store.search(
            np.array([1.0, 0.0, 0.0]),
            top_k=10,
        )

        self.assertEqual(len(results), 3)

    def test_invalid_top_k(self):
        with self.assertRaises(ValueError):
            self.store.search(
                np.array([1.0, 0.0, 0.0]),
                top_k=0,
            )

    def test_invalid_query_dimension(self):
        self.store.add_embeddings(self.chunks)

        with self.assertRaises(ValueError):
            self.store.search(np.array([1.0, 0.0]))

    def test_invalid_embedding_dimension(self):
        invalid_chunks = [
            {
                "text": "Invalid chunk",
                "embedding": np.array([1.0, 0.0]),
            }
        ]

        with self.assertRaises(ValueError):
            self.store.add_embeddings(invalid_chunks)

    def test_empty_chunks(self):
        self.store.add_embeddings([])

        self.assertEqual(self.store.index.ntotal, 0)

    def test_non_finite_embedding(self):
        invalid_chunks = [
            {
                "text": "Invalid chunk",
                "embedding": np.array([1.0, np.nan, 0.0]),
            }
        ]

        with self.assertRaises(ValueError):
            self.store.add_embeddings(invalid_chunks)

    def test_zero_query_vector(self):
        self.store.add_embeddings(self.chunks)

        with self.assertRaises(ValueError):
            self.store.search(np.zeros(3))

    def test_add_embeddings_wrong_type(self):
        with self.assertRaises(TypeError):
            self.store.add_embeddings("invalid")

    def test_search_invalid_top_k_type(self):
        with self.assertRaises(ValueError):
            self.store.search(
                np.array([1.0, 0.0, 0.0]),
                top_k=True,
            )


if __name__ == "__main__":
    unittest.main()
