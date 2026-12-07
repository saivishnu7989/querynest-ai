from contextlib import asynccontextmanager
from pathlib import Path
from src.llm.groq_client import GroqLLMClient
from src.rag.pipeline import RAGPipeline

from fastapi import FastAPI, Request

from src.embeddings.embedder import TextEmbedder
from src.vectorstore.faiss_store import FAISSVectorStore
from src.api.services.document_processor import DocumentProcessor

# Project root directory
BASE_DIR = Path(__file__).resolve().parents[2]

# Persistent vector database directory
VECTOR_STORE_DIR = BASE_DIR / "data" / "vector_store"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize shared resources when the API starts."""

    # 1. Load the embedding model once
    embedder = TextEmbedder()

    # 2. Load existing FAISS database or create a new one
    index_file = VECTOR_STORE_DIR / "index.faiss"
    metadata_file = VECTOR_STORE_DIR / "metadata.json"

    if index_file.exists() or metadata_file.exists():
        vector_store = FAISSVectorStore.load(VECTOR_STORE_DIR)

        if vector_store.dimension != embedder.embedding_dimension:
            raise ValueError(
                "FAISS dimension does not match embedding model dimension."
            )
    else:
        vector_store = FAISSVectorStore(dimension=embedder.embedding_dimension)

    # Initialize Groq LLM client
    llm_client = GroqLLMClient()

    # Initialize RAG pipeline
    rag_pipeline = RAGPipeline(
        embedder=embedder,
        vector_store=vector_store,
        llm_client=llm_client,
    )

    app.state.rag_pipeline = rag_pipeline

    # 3. Initialize document processor
    processor = DocumentProcessor(
        embedder=embedder,
        vector_store=vector_store,
    )

    # 4. Store shared resources in application state
    app.state.embedder = embedder
    app.state.vector_store = vector_store
    app.state.document_processor = processor

    yield


def get_document_processor(request: Request) -> DocumentProcessor:
    """Retrieve the shared document processor."""

    return request.app.state.document_processor


def get_rag_pipeline(request: Request) -> RAGPipeline:
    """Retrieve the shared RAG pipeline."""
    return request.app.state.rag_pipeline
