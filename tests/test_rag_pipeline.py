import unittest
from unittest.mock import MagicMock

from src.rag.pipeline import RAGPipeline


class TestRAGPipeline(unittest.TestCase):

    def setUp(self):
        self.embedder = MagicMock()
        self.vector_store = MagicMock()
        self.llm_client = MagicMock()

        self.embedder.encode_query.return_value = [0.1, 0.2, 0.3]

        self.retrieved_chunks = [
            {
                "chunk_id": "page_1_chunk_1",
                "text": "Generative AI creates new content.",
                "metadata": {
                    "source": "GenAI_Sample.pdf",
                    "page_number": 1,
                    "chunk_index": 1,
                },
                "similarity_score": 0.85,
            },
            {
                "chunk_id": "page_2_chunk_1",
                "text": "Large language models generate text.",
                "metadata": {
                    "source": "GenAI_Sample.pdf",
                    "page_number": 2,
                    "chunk_index": 1,
                },
                "similarity_score": 0.78,
            },
        ]

        self.vector_store.search.return_value = self.retrieved_chunks
        self.llm_client.generate_answer.return_value = (
            "Generative AI creates new content."
        )

        self.pipeline = RAGPipeline(
            self.embedder,
            self.vector_store,
            self.llm_client,
        )

    def test_successful_question_answering(self):
        result = self.pipeline.answer_question("What is Generative AI?")

        self.assertEqual(
            result["answer"],
            "Generative AI creates new content.",
        )
        self.assertEqual(len(result["sources"]), 2)
        self.embedder.encode_query.assert_called_once()
        self.vector_store.search.assert_called_once()

    def test_retrieval_context_is_sent_to_llm(self):
        self.pipeline.answer_question("What is Generative AI?")

        kwargs = self.llm_client.generate_answer.call_args.kwargs

        self.assertIn(
            "Generative AI creates new content.",
            kwargs["context"],
        )
        self.assertIn("GenAI_Sample.pdf", kwargs["context"])
        self.assertIn("Page: 1", kwargs["context"])

    def test_top_k_is_forwarded(self):
        self.pipeline.answer_question(
            "What is Generative AI?",
            top_k=5,
        )

        self.vector_store.search.assert_called_once_with(
            self.embedder.encode_query.return_value,
            top_k=5,
        )

    def test_empty_question(self):
        with self.assertRaises(ValueError):
            self.pipeline.answer_question(" ")

    def test_invalid_top_k(self):
        with self.assertRaises(ValueError):
            self.pipeline.answer_question(
                "What is Generative AI?",
                top_k=0,
            )

    def test_no_relevant_chunks(self):
        self.vector_store.search.return_value = []

        result = self.pipeline.answer_question("What is Generative AI?")

        self.assertEqual(result["sources"], [])
        self.assertEqual(result["retrieved_chunks"], [])
        self.assertIn("couldn't find", result["answer"])

        self.llm_client.generate_answer.assert_not_called()

    def test_duplicate_source_pages_are_removed(self):
        self.retrieved_chunks.append(
            {
                "chunk_id": "page_1_chunk_2",
                "text": "Another relevant passage.",
                "metadata": {
                    "source": "GenAI_Sample.pdf",
                    "page_number": 1,
                    "chunk_index": 2,
                },
                "similarity_score": 0.70,
            }
        )

        result = self.pipeline.answer_question("What is Generative AI?")

        self.assertEqual(len(result["sources"]), 2)


if __name__ == "__main__":
    unittest.main()
