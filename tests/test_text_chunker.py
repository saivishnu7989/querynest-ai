import unittest

from src.preprocessing.text_chunker import chunk_pages


class TestChunkPages(unittest.TestCase):

    def test_overlap_generation(self):

        pages = [{"page_number": 1, "text": "0123456789ABCDEFGHIJ"}]

        chunks = chunk_pages(pages, "demo.pdf", chunk_size=10, chunk_overlap=3)

        self.assertEqual(
            [c["text"] for c in chunks], ["0123456789", "789ABCDEFG", "EFGHIJ"]
        )

    def test_short_text(self):

        pages = [{"page_number": 1, "text": "Hello RAG"}]

        chunks = chunk_pages(pages, "demo.pdf", 10, 2)

        self.assertEqual(len(chunks), 1)

    def test_empty_page(self):

        pages = [{"page_number": 1, "text": "   "}]

        chunks = chunk_pages(pages, "demo.pdf", 10, 2)

        self.assertEqual(len(chunks), 0)

    def test_metadata_preservation(self):

        pages = [{"page_number": 3, "text": "Testing document metadata."}]

        chunks = chunk_pages(pages, "sample.pdf", 100, 10)

        self.assertEqual(chunks[0]["metadata"]["source"], "sample.pdf")

        self.assertEqual(chunks[0]["metadata"]["page_number"], 3)

    def test_invalid_chunk_size(self):

        with self.assertRaises(ValueError):
            chunk_pages([], "demo.pdf", 0, 0)

    def test_negative_overlap(self):

        with self.assertRaises(ValueError):
            chunk_pages([], "demo.pdf", 10, -1)

    def test_overlap_equal_to_chunk_size(self):

        with self.assertRaises(ValueError):
            chunk_pages([], "demo.pdf", 10, 10)

    def test_empty_source(self):

        with self.assertRaises(ValueError):
            chunk_pages([], "   ", 10, 2)


if __name__ == "__main__":
    unittest.main()
