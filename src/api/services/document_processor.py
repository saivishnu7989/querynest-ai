from pathlib import Path

from src.ingestion.pdf_loader import extract_pdf_pages
from src.preprocessing.text_chunker import chunk_pages
from src.embeddings.embedder import TextEmbedder
from src.vectorstore.faiss_store import FAISSVectorStore


class DocumentProcessor:
    """Process uploaded PDFs and add their embeddings to FAISS."""

    def __init__(
        self,
        embedder: TextEmbedder,
        vector_store: FAISSVectorStore,
    ):
        self.embedder = embedder
        self.vector_store = vector_store

    def process_document(self, pdf_path: str | Path) -> dict:
        pdf_path = Path(pdf_path)

        # 1. Extract PDF pages
        pages = extract_pdf_pages(pdf_path)

        if not pages:
            raise ValueError("The PDF contains no extractable pages.")

        # 2. Generate text chunks
        chunks = chunk_pages(
            pages=pages,
            source=pdf_path.name,
        )

        if not chunks:
            raise ValueError("No extractable text found in the PDF.")

        # 3. Generate embeddings
        embedded_chunks = self.embedder.encode_chunks(chunks)

        # 4. Add embeddings to FAISS
        self.vector_store.add_embeddings(embedded_chunks)

        return {
            "filename": pdf_path.name,
            "total_pages": len(pages),
            "total_chunks": len(chunks),
            "total_vectors": self.vector_store.index.ntotal,
            "status": "processed",
        }
