import unittest

from langchain_core.documents import Document

from text_splitter import CHUNK_OVERLAP, split_documents


class SplitDocumentsTests(unittest.TestCase):
    def test_chunks_keep_source_and_page_metadata_with_overlap(self) -> None:
        original = Document(
            page_content="A" * 2300,
            metadata={"source": "course.pdf", "page": 4},
        )

        chunks = split_documents([original])

        self.assertEqual([len(chunk.page_content) for chunk in chunks], [1000, 1000, 700])
        self.assertTrue(all(chunk.metadata == original.metadata for chunk in chunks))
        self.assertEqual(
            chunks[0].page_content[-CHUNK_OVERLAP:],
            chunks[1].page_content[:CHUNK_OVERLAP],
        )
        self.assertEqual(
            chunks[1].page_content[-CHUNK_OVERLAP:],
            chunks[2].page_content[:CHUNK_OVERLAP],
        )


if __name__ == "__main__":
    unittest.main()
