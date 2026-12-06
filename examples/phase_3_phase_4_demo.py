from pathlib import Path

from src.ingestion.pdf_loader import extract_pdf_pages
from src.preprocessing.text_chunker import chunk_pages
from src.embeddings.embedder import TextEmbedder
from src.vectorstore.faiss_store import FAISSVectorStore

PDF_PATH = Path("data/uploads/GenAI_Sample.pdf")
STORE_DIR = Path("data/vector_store")

INDEX_PATH = STORE_DIR / "index.faiss"
METADATA_PATH = STORE_DIR / "metadata.json"


def main():

    print("\nQUERYNEST AI - PERSISTENT PDF RETRIEVAL")

    # Initialize embedder for user query embeddings
    embedder = TextEmbedder()

    # Check whether a saved vector database exists
    if INDEX_PATH.exists() and METADATA_PATH.exists():

        print("\nSAVED VECTOR DATABASE FOUND")
        print("Loading existing FAISS index...")

        vector_store = FAISSVectorStore.load(STORE_DIR)

        print("FAISS index loaded successfully.")
        print(f"Stored vectors: {vector_store.index.ntotal}")

    else:

        print("\nNO SAVED VECTOR DATABASE FOUND")
        print("Starting document ingestion...")

        if not PDF_PATH.exists():
            raise FileNotFoundError(f"PDF file not found: {PDF_PATH}")

        # PDF extraction
        pages = extract_pdf_pages(PDF_PATH)

        print(f"Pages extracted: {len(pages)}")

        # Text chunking
        chunks = chunk_pages(
            pages,
            source=PDF_PATH.name,
            chunk_size=500,
            chunk_overlap=100,
        )

        print(f"Chunks generated: {len(chunks)}")

        # Document embeddings
        embedded_chunks = embedder.encode_chunks(chunks)

        print(f"Embedded chunks: {len(embedded_chunks)}")

        # Create FAISS vector store
        vector_store = FAISSVectorStore(dimension=embedder.embedding_dimension)

        vector_store.add_embeddings(embedded_chunks)

        print(f"Vectors stored: {vector_store.index.ntotal}")

        # Save vector database
        vector_store.save(STORE_DIR)

        print("\nVector database saved successfully.")

    # User query
    query = "What is Generative AI and how does it work?"

    print("\nUSER QUERY")
    print(query)

    # Generate query embedding
    query_embedding = embedder.encode_query(query)

    # Retrieve relevant chunks
    results = vector_store.search(
        query_embedding,
        top_k=3,
    )
    if not results:
        print("No relevant document chunks found.")
        return

    print("\nRETRIEVED DOCUMENT CHUNKS")

    for position, result in enumerate(results, start=1):

        metadata = result["metadata"]

        print(f"\nResult {position}")
        print(f"Similarity Score: {result['similarity_score']:.4f}")
        print(f"Source: {metadata['source']}")
        print(f"Page Number: {metadata['page_number']}")
        print(f"Chunk Index: {metadata['chunk_index']}")
        print(f"Content:\n{result['text']}")

    print("\nPERSISTENT SEMANTIC RETRIEVAL COMPLETED")


if __name__ == "__main__":
    main()
