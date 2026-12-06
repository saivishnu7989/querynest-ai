import unittest
from unittest.mock import MagicMock, patch

from src.llm.groq_client import GroqLLMClient


class TestGroqLLMClient(unittest.TestCase):

    @patch("src.llm.groq_client.Groq")
    def test_client_initialization(self, mock_groq):
        client = GroqLLMClient(
            api_key="test-key",
            model="test-model",
        )

        mock_groq.assert_called_once_with(api_key="test-key")
        self.assertEqual(client.model, "test-model")

    @patch("src.llm.groq_client.Groq")
    def test_missing_api_key(self, mock_groq):
        with patch.dict("os.environ", {}, clear=True):
            with patch("src.llm.groq_client.load_dotenv"):
                with self.assertRaisesRegex(ValueError, "GROQ_API_KEY"):
                    GroqLLMClient(api_key=None)

        mock_groq.assert_not_called()

    @patch("src.llm.groq_client.Groq")
    def test_generate_answer(self, mock_groq):
        mock_client = MagicMock()
        mock_groq.return_value = mock_client

        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[
                MagicMock(
                    message=MagicMock(content=" Generative AI creates new content. ")
                )
            ]
        )

        client = GroqLLMClient(api_key="test-key")
        answer = client.generate_answer(
            "What is Generative AI?",
            "Generative AI creates new content.",
        )

        self.assertEqual(answer, "Generative AI creates new content.")
        mock_client.chat.completions.create.assert_called_once()

    @patch("src.llm.groq_client.Groq")
    def test_empty_question(self, mock_groq):
        client = GroqLLMClient(api_key="test-key")

        with self.assertRaises(ValueError):
            client.generate_answer("", "Some context")

    @patch("src.llm.groq_client.Groq")
    def test_empty_context(self, mock_groq):
        client = GroqLLMClient(api_key="test-key")

        with self.assertRaises(ValueError):
            client.generate_answer("Some question", " ")

    @patch("src.llm.groq_client.Groq")
    def test_api_error(self, mock_groq):
        mock_client = MagicMock()
        mock_groq.return_value = mock_client
        mock_client.chat.completions.create.side_effect = Exception(
            "Simulated API error"
        )

        client = GroqLLMClient(api_key="test-key")

        with self.assertRaisesRegex(RuntimeError, "Failed to generate"):
            client.generate_answer("Question?", "Context")

    @patch("src.llm.groq_client.Groq")
    def test_invalid_temperature(self, mock_groq):
        with self.assertRaises(ValueError):
            GroqLLMClient(
                api_key="test-key",
                temperature=3,
            )

    @patch("src.llm.groq_client.Groq")
    def test_invalid_max_tokens(self, mock_groq):
        with self.assertRaises(ValueError):
            GroqLLMClient(
                api_key="test-key",
                max_tokens=0,
            )


if __name__ == "__main__":
    unittest.main()
