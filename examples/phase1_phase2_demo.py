from pathlib import Path

from src.ingestion.pdf_loader import extract_pdf_pages
from src.preprocessing.text_chunker import chunk_pages


def main():

    # PDF file location
    pdf_path = Path("data/uploads/GenAI_Sample.pdf")

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    # Step 1: Extract PDF pages
    pages = extract_pdf_pages(pdf_path)

    print("=" * 50)
    print("PDF EXTRACTION SUMMARY")
    print("=" * 50)

    print("Total pages:", len(pages))

    # Step 2: Generate chunks
    chunks = chunk_pages(
        pages=pages, source=pdf_path.name, chunk_size=500, chunk_overlap=100
    )

    print("\n" + "=" * 50)
    print("CHUNKING SUMMARY")
    print("=" * 50)

    print("Total chunks:", len(chunks))

    # Step 3: Display first 3 chunks
    for chunk in chunks[:3]:

        print("\n" + "-" * 50)

        print("Chunk ID:", chunk["chunk_id"])

        print("Source:", chunk["metadata"]["source"])

        print("Page Number:", chunk["metadata"]["page_number"])

        print("Chunk Index:", chunk["metadata"]["chunk_index"])

        print("Characters:", len(chunk["text"]))

        print("Text Preview:")
        print(chunk["text"])

    # Step 4: Verify overlap with sample text
    sample_pages = [{"page_number": 1, "text": "0123456789ABCDEFGHIJ"}]

    demo_chunks = chunk_pages(
        pages=sample_pages, source="demo.pdf", chunk_size=10, chunk_overlap=3
    )

    print("\n" + "=" * 50)
    print("OVERLAP EXPERIMENT")
    print("=" * 50)

    for chunk in demo_chunks:
        print(chunk["text"])


if __name__ == "__main__":
    main()
