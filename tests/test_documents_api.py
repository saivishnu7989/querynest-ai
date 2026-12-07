import unittest
import tempfile

from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from src.api.main import app
from src.api.dependencies import get_document_processor
import src.api.routes.documents as documents


class TestDocumentUploadAPI(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()

        self.upload_dir = Path(self.temp_dir.name) / "uploads"
        self.vector_store_dir = Path(self.temp_dir.name) / "vector_store"

        self.upload_dir.mkdir(parents=True)

        self.upload_patch = patch.object(
            documents,
            "UPLOAD_DIR",
            self.upload_dir,
        )
        self.vector_patch = patch.object(
            documents,
            "VECTOR_STORE_DIR",
            self.vector_store_dir,
        )

        self.upload_patch.start()
        self.vector_patch.start()

        self.processor = Mock()
        self.processor.vector_store = Mock()

        self.snapshot = object()
        self.processor.vector_store.create_snapshot.return_value = self.snapshot

        self.processor.process_document.return_value = {
            "filename": "test.pdf",
            "total_pages": 2,
            "total_chunks": 4,
            "total_vectors": 4,
            "status": "processed",
        }

        app.dependency_overrides[get_document_processor] = lambda: self.processor

        self.client = TestClient(app)

        self.pdf_content = b"%PDF-1.4\nsample PDF content"

    def tearDown(self):
        app.dependency_overrides.clear()

        self.upload_patch.stop()
        self.vector_patch.stop()

        self.temp_dir.cleanup()

    def upload(self, filename="test.pdf", content=None):
        if content is None:
            content = self.pdf_content

        return self.client.post(
            "/documents/upload",
            files={
                "file": (
                    filename,
                    content,
                    "application/pdf",
                )
            },
        )

    def test_successful_pdf_upload(self):
        response = self.upload()

        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()["status"], "processed")

        self.processor.process_document.assert_called_once()
        self.processor.vector_store.save.assert_called_once()

        self.assertEqual(len(list(self.upload_dir.glob("*.pdf"))), 1)

    def test_duplicate_pdf_upload(self):
        existing_file = self.upload_dir / "existing.pdf"
        existing_file.write_bytes(self.pdf_content)

        response = self.upload(filename="duplicate.pdf")

        self.assertEqual(response.status_code, 409)
        self.assertIn("already been uploaded", response.json()["detail"])

        self.processor.process_document.assert_not_called()

        self.assertEqual(len(list(self.upload_dir.glob("*.pdf"))), 1)

    def test_invalid_pdf_content(self):
        response = self.upload(content=b"This is not a PDF")

        self.assertEqual(response.status_code, 400)

        self.processor.process_document.assert_not_called()
        self.assertEqual(len(list(self.upload_dir.glob("*.pdf"))), 0)

    def test_non_pdf_file(self):
        response = self.upload(filename="document.txt")

        self.assertEqual(response.status_code, 400)

        self.processor.process_document.assert_not_called()
        self.assertEqual(len(list(self.upload_dir.iterdir())), 0)

    def test_processing_failure_restores_snapshot(self):
        self.processor.process_document.side_effect = RuntimeError(
            "Internal processing secret"
        )

        response = self.upload()

        self.assertEqual(response.status_code, 500)

        self.processor.vector_store.restore_snapshot.assert_called_once_with(
            self.snapshot
        )

        self.assertNotIn("Internal processing secret", response.text)
        self.assertEqual(len(list(self.upload_dir.glob("*.pdf"))), 0)

    def test_persistence_failure_restores_snapshot(self):
        self.processor.vector_store.save.side_effect = RuntimeError(
            "Database internal secret"
        )

        response = self.upload()

        self.assertEqual(response.status_code, 500)

        self.processor.process_document.assert_called_once()

        self.processor.vector_store.restore_snapshot.assert_called_once_with(
            self.snapshot
        )

        self.assertNotIn("Database internal secret", response.text)
        self.assertEqual(len(list(self.upload_dir.glob("*.pdf"))), 0)


if __name__ == "__main__":
    unittest.main()
