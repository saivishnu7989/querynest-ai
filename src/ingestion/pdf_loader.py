
from pathlib import Path
import pymupdf


def extract_pdf_pages(pdf_path: str | Path) -> list[dict]:
    """
    Extract text from a PDF document page by page.

    Args:
        pdf_path: Path to the PDF document.

    Returns:
        List of dictionaries containing page numbers and extracted text.
    """

    path = Path(pdf_path)

    # Validate the file path
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")

    if path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    extracted_pages = []

    try:
        # Open the PDF document
        with pymupdf.open(path) as document:

            if document.is_encrypted:
                raise ValueError(
                    "Password-protected PDFs are not supported yet."
                )

            # Iterate through every page
            for page_number, page in enumerate(document, start=1):

                # Extract and clean page text
                page_text = page.get_text(
                    "text", sort=True
                ).strip()

                # Store text with its source metadata
                extracted_pages.append({
                    "page_number": page_number,
                    "text": page_text
                })

    except pymupdf.FileDataError as error:
        raise ValueError(
            f"Unable to read PDF file: {error}"
        ) from error

    return extracted_pages
