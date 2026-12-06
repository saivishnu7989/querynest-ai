import sys
from pathlib import Path

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.llm.groq_client import GroqLLMClient

llm = GroqLLMClient()

answer = llm.generate_answer(
    question="What is Generative AI?",
    context=(
        "Generative AI is a type of artificial intelligence "
        "that can generate new content such as text, images, "
        "audio, and code."
    ),
)

print("\nQueryNest AI Answer:")
print(answer)
