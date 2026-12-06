from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, UploadFile, status

router = APIRouter(prefix="/documents", tags=["Documents"])

# Project root directory
BASE_DIR = Path(__file__).resolve().parents[3]

# Upload directory
UPLOAD_DIR = BASE_DIR / "data" / "uploads"

MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB


@router.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_document(file: UploadFile = File(...)):

    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided.")

    if Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    # Generate a unique filename to avoid overwriting files
    saved_filename = f"{uuid4().hex}.pdf"
    file_path = UPLOAD_DIR / saved_filename

    total_size = 0

    try:
        with file_path.open("wb") as destination:

            # Check PDF file signature
            first_chunk = await file.read(1024 * 1024)

            if not first_chunk.startswith(b"%PDF-"):
                raise HTTPException(status_code=400, detail="Invalid PDF file.")

            total_size += len(first_chunk)

            if total_size > MAX_FILE_SIZE:
                raise HTTPException(
                    status_code=413, detail="File size exceeds the 20 MB limit."
                )

            destination.write(first_chunk)

            while True:
                chunk = await file.read(1024 * 1024)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413, detail="File size exceeds the 20 MB limit."
                    )

                destination.write(chunk)

    except Exception:
        file_path.unlink(missing_ok=True)
        raise

    finally:
        await file.close()

    return {
        "message": "Document uploaded successfully.",
        "filename": saved_filename,
        "original_filename": Path(file.filename).name,
        "file_size": total_size,
        "status": "uploaded",
    }
