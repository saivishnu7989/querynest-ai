def chunk_pages(
    pages: list[dict], source: str, chunk_size: int = 500, chunk_overlap: int = 100
) -> list[dict]:
    """
    Divide extracted PDF pages into smaller text chunks.

    Args:
        pages: Extracted PDF pages from the PDF loader.
        source: Original PDF filename.
        chunk_size: Maximum target characters per chunk.
        chunk_overlap: Characters repeated between chunks.

    Returns:
        List of chunks with text and source metadata.
    """

    # Validate chunk size
    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    # Validate overlap
    if chunk_overlap < 0:
        raise ValueError("Chunk overlap cannot be negative.")

    if chunk_overlap >= chunk_size:
        raise ValueError("Chunk overlap must be smaller than chunk size.")

    if not source.strip():
        raise ValueError("Source filename cannot be empty.")

    chunks = []

    # Process each PDF page independently
    for page in pages:

        page_number = page["page_number"]
        text = page["text"]

        # Validate page data
        if not isinstance(page_number, int) or page_number < 1:
            raise ValueError("Invalid PDF page number.")

        if not isinstance(text, str):
            raise TypeError("Page text must be a string.")

        # Remove unnecessary leading/trailing whitespace
        text = text.strip()

        # Skip empty pages
        if not text:
            continue

        start = 0
        chunk_index = 1

        # Generate chunks
        while start < len(text):

            end = min(start + chunk_size, len(text))

            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append(
                    {
                        "chunk_id": (f"page_{page_number}_chunk_{chunk_index}"),
                        "text": chunk_text,
                        "metadata": {
                            "source": source,
                            "page_number": page_number,
                            "chunk_index": chunk_index,
                        },
                    }
                )

            # Stop after reaching the end of the page
            if end == len(text):
                break

            # Move forward while preserving overlap
            start = end - chunk_overlap
            chunk_index += 1

    return chunks
