import hashlib
import logging
from pathlib import Path
from uuid import uuid4

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    UploadFile,
    status,
)

from src.api.dependencies import (
    get_document_processor,
    VECTOR_STORE_DIR,
)
from src.api.services.document_processor import DocumentProcessor

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["Documents"])

BASE_DIR = Path(__file__).resolve().parents[3]
UPLOAD_DIR = BASE_DIR / "data" / "uploads"

MAX_FILE_SIZE = 20 * 1024 * 1024
CHUNK_SIZE = 1024 * 1024


def calculate_file_hash(file_path: Path) -> str:
    """Calculate SHA-256 hash of a file."""

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        while chunk := file.read(CHUNK_SIZE):
            sha256.update(chunk)

    return sha256.hexdigest()


def is_duplicate_document(file_path: Path) -> bool:
    """Check whether identical PDF content already exists."""

    uploaded_files = UPLOAD_DIR.glob("*.pdf")

    current_hash = calculate_file_hash(file_path)

    for existing_file in uploaded_files:
        if existing_file == file_path:
            continue

        if calculate_file_hash(existing_file) == current_hash:
            return True

    return False


@router.post(
    "/upload",
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    file: UploadFile = File(...),
    processor: DocumentProcessor = Depends(get_document_processor),
):
    file_path = None

    try:
        # 1. Validate filename.
        if not file.filename:
            raise HTTPException(
                status_code=400,
                detail="No filename provided.",
            )

        original_filename = Path(file.filename).name

        # 2. Validate file extension.
        if Path(original_filename).suffix.lower() != ".pdf":
            raise HTTPException(
                status_code=400,
                detail="Only PDF files are supported.",
            )

        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

        # 3. Generate a unique filename.
        saved_filename = f"{uuid4().hex}.pdf"
        file_path = UPLOAD_DIR / saved_filename

        total_size = 0

        # 4. Save and validate the uploaded PDF.
        with file_path.open("wb") as destination:

            first_chunk = await file.read(CHUNK_SIZE)

            if not first_chunk.startswith(b"%PDF-"):
                raise HTTPException(
                    status_code=400,
                    detail="Invalid PDF file.",
                )

            total_size += len(first_chunk)

            if total_size > MAX_FILE_SIZE:
                raise HTTPException(
                    status_code=413,
                    detail="File size exceeds the 20 MB limit.",
                )

            destination.write(first_chunk)

            while True:
                chunk = await file.read(CHUNK_SIZE)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="File size exceeds the 20 MB limit.",
                    )

                destination.write(chunk)

        # 5. Detect duplicate document content.
        if is_duplicate_document(file_path):
            raise HTTPException(
                status_code=409,
                detail="This document has already been uploaded.",
            )

        # 6. Create a snapshot before modifying FAISS.
        vector_store = processor.vector_store
        snapshot = vector_store.create_snapshot()

        try:
            # 7. Extract, chunk, embed and index the document.
            processing_result = processor.process_document(file_path)

            # 8. Persist the updated vector database.
            vector_store.save(VECTOR_STORE_DIR)

        except Exception:
            # Restore the exact previous in-memory state.
            vector_store.restore_snapshot(snapshot)

            raise

        # 9. Return successful response.
        return {
            "message": "Document uploaded and processed successfully.",
            "filename": saved_filename,
            "original_filename": original_filename,
            "file_size": total_size,
            "processing": processing_result,
            "status": "processed",
        }

    except HTTPException:
        if file_path is not None:
            file_path.unlink(missing_ok=True)

        raise

    except Exception:
        logger.exception("Document upload or processing failed.")

        if file_path is not None:
            file_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail="Document upload or processing failed. Please try again.",
        )

    finally:
        await file.close()
