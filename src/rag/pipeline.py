class RAGPipeline:
    """Connect query embedding, FAISS retrieval, and LLM generation."""

    def __init__(self, embedder, vector_store, llm_client):
        self.embedder = embedder
        self.vector_store = vector_store
        self.llm_client = llm_client

    @staticmethod
    def _build_context(retrieved_chunks: list[dict]) -> str:
        """Format retrieved chunks with their source information."""

        context_parts = []

        for chunk in retrieved_chunks:
            metadata = chunk.get("metadata", {})

            source = metadata.get("source", "Unknown source")
            page = metadata.get("page_number", "Unknown")
            chunk_id = chunk.get("chunk_id", "Unknown")

            context_parts.append(
                f"[Source: {source} | Page: {page} | "
                f"Chunk: {chunk_id}]\n"
                f"{chunk['text']}"
            )

        return "\n\n".join(context_parts)

    @staticmethod
    def _build_sources(retrieved_chunks: list[dict]) -> list[dict]:
        """Return unique source references for the answer."""

        sources = []
        seen = set()

        for chunk in retrieved_chunks:
            metadata = chunk.get("metadata", {})

            source = metadata.get("source", "Unknown source")
            page = metadata.get("page_number", "Unknown")
            key = (source, page)

            if key in seen:
                continue

            seen.add(key)

            sources.append(
                {
                    "source": source,
                    "page_number": page,
                    "chunk_id": chunk.get("chunk_id"),
                    "similarity_score": chunk.get("similarity_score"),
                }
            )

        return sources

    @staticmethod
    def _build_retrieved_chunks(retrieved_chunks: list[dict]) -> list[dict]:
        """Remove internal embedding vectors before returning API data."""

        return [
            {
                key: value
                for key, value in chunk.items()
                if key != "embedding"
            }
            for chunk in retrieved_chunks
        ]

    def answer_question(
        self,
        question: str,
        top_k: int = 3,
    ) -> dict:
        """Retrieve relevant chunks and generate a grounded answer."""

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must be a non-empty string.")

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        query_embedding = self.embedder.encode_query(question)

        retrieved_chunks = self.vector_store.search(
            query_embedding,
            top_k=top_k,
        )

        if not retrieved_chunks:
            return {
                "question": question,
                "answer": (
                    "I couldn't find relevant information in "
                    "the available documents."
                ),
                "sources": [],
                "retrieved_chunks": [],
            }

        context = self._build_context(retrieved_chunks)

        answer = self.llm_client.generate_answer(
            question=question,
            context=context,
        )

        return {
            "question": question,
            "answer": answer,
            "sources": self._build_sources(retrieved_chunks),
            "retrieved_chunks": self._build_retrieved_chunks(retrieved_chunks),
        }
