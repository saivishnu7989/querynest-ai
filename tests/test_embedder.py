import unittest
from unittest.mock import patch, MagicMock

import numpy as np

from src.embeddings.embedder import TextEmbedder


class TestTextEmbedder(unittest.TestCase):

    def setUp(self):
        self.mock_model_patcher = patch("src.embeddings.embedder.SentenceTransformer")
        self.mock_model_class = self.mock_model_patcher.start()

        self.addCleanup(self.mock_model_patcher.stop)

        self.mock_model = MagicMock()
        self.mock_model.get_embedding_dimension.return_value = 384
        self.mock_model_class.return_value = self.mock_model

        self.embedder = TextEmbedder()

    def test_encode_texts_shape(self):
        self.mock_model.encode.return_value = np.ones((2, 384), dtype=np.float32)

        embeddings = self.embedder.encode_texts(["First sentence", "Second sentence"])

        self.assertEqual(embeddings.shape, (2, 384))

    def test_encode_texts_dtype(self):
        self.mock_model.encode.return_value = np.ones((2, 384), dtype=np.float64)

        embeddings = self.embedder.encode_texts(["First sentence", "Second sentence"])

        self.assertEqual(embeddings.dtype, np.float32)

    def test_encode_texts_empty_input(self):
        embeddings = self.embedder.encode_texts([])

        self.assertEqual(embeddings.shape, (0, 384))
        self.assertEqual(embeddings.dtype, np.float32)
        self.mock_model.encode.assert_not_called()

    def test_encode_texts_invalid_input(self):
        with self.assertRaises(ValueError):
            self.embedder.encode_texts(["Valid text", ""])

    def test_encode_texts_wrong_type(self):
        with self.assertRaises(TypeError):
            self.embedder.encode_texts("Not a list")

    def test_encode_chunks_metadata_preservation(self):
        self.mock_model.encode.return_value = np.ones((1, 384), dtype=np.float32)

        chunks = [
            {
                "text": "Electricity consumption data",
                "source": "report.pdf",
                "page_number": 1,
                "chunk_index": 0,
            }
        ]

        result = self.embedder.encode_chunks(chunks)

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["source"], "report.pdf")
        self.assertEqual(result[0]["page_number"], 1)
        self.assertIn("embedding", result[0])
        self.assertEqual(result[0]["embedding"].shape, (384,))

        # Original chunk should remain unchanged.
        self.assertNotIn("embedding", chunks[0])

    def test_encode_chunks_empty_input(self):
        result = self.embedder.encode_chunks([])

        self.assertEqual(result, [])

    def test_encode_chunks_missing_text(self):
        with self.assertRaises(ValueError):
            self.embedder.encode_chunks([{"source": "report.pdf"}])

    def test_encode_query(self):
        self.mock_model.encode.return_value = np.ones((1, 384), dtype=np.float32)

        embedding = self.embedder.encode_query("What is electricity consumption?")

        self.assertEqual(embedding.shape, (384,))

    def test_encode_query_empty_input(self):
        with self.assertRaises(ValueError):
            self.embedder.encode_query("")


if __name__ == "__main__":
    unittest.main()
