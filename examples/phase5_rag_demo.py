import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.embeddings.embedder import TextEmbedder
from src.vectorstore.faiss_store import FAISSVectorStore
from src.llm.groq_client import GroqLLMClient
from src.rag.pipeline import RAGPipeline


def main():
    vector_store_path = PROJECT_ROOT / "data" / "vector_store"

    # Load existing document embeddings
    vector_store = FAISSVectorStore.load(vector_store_path)

    # Initialize the components
    embedder = TextEmbedder()
    llm_client = GroqLLMClient()

    # Connect the complete RAG pipeline
    rag = RAGPipeline(
        embedder=embedder,
        vector_store=vector_store,
        llm_client=llm_client,
    )

    question = input("\nAsk a question about your PDF: ").strip()

    result = rag.answer_question(question, top_k=3)

    print("\n" + "=" * 60)
    print("QUERYNEST AI ANSWER")
    print("=" * 60)
    print(result["answer"])

    print("\nSOURCES:")
    for source in result["sources"]:
        print(
            f"- {source['source']} | "
            f"Page: {source['page_number']} | "
            f"Similarity: {source['similarity_score']:.4f}"
        )

    print("=" * 60)


if __name__ == "__main__":
    main()
