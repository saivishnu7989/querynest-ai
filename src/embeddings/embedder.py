from sentence_transformers import SentenceTransformer
import numpy as np


class TextEmbedder:
    """Generate normalized text embeddings using Sentence Transformers."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.model = SentenceTransformer(model_name)
        self.embedding_dimension = self.model.get_embedding_dimension()

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        """Convert a list of texts into numerical embeddings."""

        if not isinstance(texts, list):
            raise TypeError("Texts must be provided as a list.")

        if not texts:
            return np.empty(
                (0, self.embedding_dimension),
                dtype=np.float32,
            )

        if not all(isinstance(text, str) and text.strip() for text in texts):
            raise ValueError("All texts must be non-empty strings.")

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        return np.asarray(embeddings, dtype=np.float32)

    def encode_chunks(self, chunks: list[dict]) -> list[dict]:
        """Generate embeddings while preserving chunk metadata."""

        if not isinstance(chunks, list):
            raise TypeError("Chunks must be provided as a list.")

        if not chunks:
            return []

        for index, chunk in enumerate(chunks):
            if not isinstance(chunk, dict):
                raise TypeError(f"Chunk at index {index} must be a dictionary.")

            if "text" not in chunk:
                raise ValueError(f"Chunk at index {index} is missing the 'text' field.")

        texts = [chunk["text"] for chunk in chunks]
        embeddings = self.encode_texts(texts)

        embedded_chunks = []

        for chunk, embedding in zip(chunks, embeddings):
            embedded_chunk = chunk.copy()
            embedded_chunk["embedding"] = embedding
            embedded_chunks.append(embedded_chunk)

        return embedded_chunks

    def encode_query(self, query: str) -> np.ndarray:
        """Generate an embedding for a user's query."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        return self.encode_texts([query])[0]
