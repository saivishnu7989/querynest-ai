import unittest
from unittest.mock import Mock

from fastapi.testclient import TestClient

from src.api.main import app
from src.api.dependencies import get_rag_pipeline


class TestQuestionAnsweringAPI(unittest.TestCase):

    def setUp(self):
        self.pipeline = Mock()

        self.pipeline.answer_question.return_value = {
            "question": "What is Generative AI?",
            "answer": "Generative AI creates new content.",
            "sources": [
                {
                    "source": "GenAI_Sample.pdf",
                    "page_number": 1,
                    "chunk_id": "page_1_chunk_1",
                    "similarity_score": 0.75,
                }
            ],
            "retrieved_chunks": [],
        }

        app.dependency_overrides[get_rag_pipeline] = lambda: self.pipeline

        self.client = TestClient(app)

    def tearDown(self):
        app.dependency_overrides.clear()

    def test_successful_question(self):
        response = self.client.post(
            "/ask",
            json={
                "question": "What is Generative AI?",
                "top_k": 3,
            },
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(
            data["answer"],
            "Generative AI creates new content.",
        )

        self.assertEqual(len(data["sources"]), 1)

        self.pipeline.answer_question.assert_called_once_with(
            question="What is Generative AI?",
            top_k=3,
        )

    def test_empty_question(self):
        response = self.client.post(
            "/ask",
            json={
                "question": "",
                "top_k": 3,
            },
        )

        self.assertEqual(response.status_code, 422)
        self.pipeline.answer_question.assert_not_called()

    def test_invalid_top_k(self):
        response = self.client.post(
            "/ask",
            json={
                "question": "What is Generative AI?",
                "top_k": 15,
            },
        )

        self.assertEqual(response.status_code, 422)
        self.pipeline.answer_question.assert_not_called()

    def test_zero_top_k(self):
        response = self.client.post(
            "/ask",
            json={
                "question": "What is Generative AI?",
                "top_k": 0,
            },
        )

        self.assertEqual(response.status_code, 422)

    def test_pipeline_value_error(self):
        self.pipeline.answer_question.side_effect = ValueError("Invalid question.")

        response = self.client.post(
            "/ask",
            json={
                "question": "What is Generative AI?",
                "top_k": 3,
            },
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"], "Invalid question.")

    def test_pipeline_internal_error(self):
        self.pipeline.answer_question.side_effect = RuntimeError(
            "Internal processing error."
        )

        response = self.client.post(
            "/ask",
            json={
                "question": "What is Generative AI?",
                "top_k": 3,
            },
        )

        self.assertEqual(response.status_code, 500)
        self.assertEqual(
            response.json()["detail"],
            "Unable to generate an answer. Please try again.",
        )


if __name__ == "__main__":
    unittest.main()
