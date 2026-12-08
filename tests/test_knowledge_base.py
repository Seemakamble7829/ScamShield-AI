import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app.knowledge_base import (
    GeminiEmbedder,
    KnowledgeBase,
    RetrievedChunk,
    format_retrieved_context,
    load_document,
    prepare_retrieved_context,
    split_text,
)


class DocumentLoadingTests(unittest.TestCase):
    def test_load_text_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "guide.txt"
            path.write_text("  Avoid sharing passwords.  ", encoding="utf-8")
            self.assertEqual(load_document(path), ("Avoid sharing passwords.", "guide.txt"))

    def test_rejects_unsupported_document_type(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "guide.docx"
            path.write_text("content", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Only .txt and .pdf"):
                load_document(path)

    def test_load_pdf_extracts_page_text(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "guide.pdf"
            path.write_bytes(b"%PDF")
            reader = SimpleNamespace(
                is_encrypted=False,
                pages=[SimpleNamespace(extract_text=lambda: "Verify requests independently.")],
            )
            with patch("app.knowledge_base.PdfReader", return_value=reader):
                self.assertEqual(
                    load_document(path),
                    ("Verify requests independently.", "guide.pdf"),
                )

    def test_rejects_encrypted_pdf(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "guide.pdf"
            path.write_bytes(b"%PDF")
            reader = SimpleNamespace(is_encrypted=True)
            with patch("app.knowledge_base.PdfReader", return_value=reader):
                with self.assertRaisesRegex(ValueError, "Encrypted PDFs"):
                    load_document(path)

    def test_chunking_respects_limits_and_overlap(self):
        chunks = split_text("one two three four five six", chunk_size=12, chunk_overlap=3)
        self.assertTrue(chunks)
        self.assertTrue(all(len(chunk) <= 12 for chunk in chunks))
        self.assertIn("four", " ".join(chunks))

    def test_invalid_chunk_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            split_text("content", chunk_size=10, chunk_overlap=10)


class GeminiEmbedderTests(unittest.TestCase):
    def test_documents_use_retrieval_document_task_type(self):
        client = SimpleNamespace(
            models=SimpleNamespace(
                embed_content=Mock(
                    return_value=SimpleNamespace(
                        embeddings=[SimpleNamespace(values=[0.1, 0.2])]
                    )
                )
            )
        )
        embedder = GeminiEmbedder(client=client)
        self.assertEqual(embedder.embed_documents(["advice"]), [[0.1, 0.2]])
        self.assertEqual(
            client.models.embed_content.call_args.kwargs["config"].task_type,
            "RETRIEVAL_DOCUMENT",
        )

    def test_empty_input_does_not_make_api_call(self):
        client = SimpleNamespace(models=SimpleNamespace(embed_content=Mock()))
        self.assertEqual(GeminiEmbedder(client=client).embed_documents([]), [])
        client.models.embed_content.assert_not_called()


class KnowledgeBaseTests(unittest.TestCase):
    def test_ingest_and_search_use_chroma_collection(self):
        collection = Mock()
        collection.count.side_effect = [2, 2]
        collection.query.return_value = {
            "documents": [["Avoid paying fees to claim a prize."]],
            "metadatas": [[{"source": "guide.txt", "chunk_index": 0}]],
            "distances": [[0.12]],
        }
        embedder = Mock()
        embedder.embed_documents.return_value = [[0.1, 0.2], [0.2, 0.3]]
        embedder.embed_query.return_value = [0.15, 0.25]
        knowledge_base = KnowledgeBase(collection=collection, embedder=embedder)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "guide.txt"
            path.write_text(
                "Avoid paying fees to claim a prize. " * 60,
                encoding="utf-8",
            )
            count = knowledge_base.ingest_file(path)

        self.assertGreaterEqual(count, 2)
        collection.delete.assert_called_once_with(where={"source": "guide.txt"})
        collection.upsert.assert_called_once()

        results = knowledge_base.search("claiming prize")
        self.assertEqual(results[0].source, "guide.txt")
        self.assertEqual(results[0].citation_id, "[1]")
        self.assertIn("[1] Source: guide.txt", format_retrieved_context(results))
        collection.query.assert_called_once()

    def test_ingest_accepts_original_upload_filename(self):
        collection = Mock()
        embedder = Mock()
        embedder.embed_documents.return_value = [[0.1, 0.2]]
        knowledge_base = KnowledgeBase(collection=collection, embedder=embedder)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "temporary-upload.txt"
            path.write_text("Avoid sharing passwords.", encoding="utf-8")
            knowledge_base.ingest_file(path, source_name="guidance.txt")

        self.assertEqual(
            collection.upsert.call_args.kwargs["metadatas"][0]["source"],
            "guidance.txt",
        )

    def test_empty_search_is_rejected_without_embedding(self):
        collection = Mock()
        embedder = Mock()
        knowledge_base = KnowledgeBase(collection=collection, embedder=embedder)
        with self.assertRaisesRegex(ValueError, "cannot be empty"):
            knowledge_base.search(" ")
        embedder.embed_query.assert_not_called()

    def test_empty_collection_returns_no_results_without_embedding(self):
        collection = Mock()
        collection.count.return_value = 0
        embedder = Mock()
        knowledge_base = KnowledgeBase(collection=collection, embedder=embedder)
        self.assertEqual(knowledge_base.search("fraud prevention"), [])
        embedder.embed_query.assert_not_called()

    def test_metadata_filter_and_relevance_threshold_are_applied(self):
        collection = Mock()
        collection.count.return_value = 4
        collection.query.return_value = {
            "documents": [["Relevant text", "Weak match"]],
            "metadatas": [[
                {"source": "guide.txt", "chunk_index": 0},
                {"source": "guide.txt", "chunk_index": 1},
            ]],
            "distances": [[0.2, 0.9]],
        }
        embedder = Mock()
        embedder.embed_query.return_value = [0.1, 0.2]
        knowledge_base = KnowledgeBase(collection=collection, embedder=embedder)

        results = knowledge_base.search(
            "password safety",
            metadata_filter={"source": "guide.txt"},
            max_distance=0.5,
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].text, "Relevant text")
        self.assertEqual(results[0].citation_id, "[1]")
        self.assertEqual(
            collection.query.call_args.kwargs["where"],
            {"source": "guide.txt"},
        )

    def test_invalid_relevance_threshold_is_rejected(self):
        knowledge_base = KnowledgeBase(collection=Mock(), embedder=Mock())
        with self.assertRaisesRegex(ValueError, "between 0 and 2"):
            knowledge_base.search("query", max_distance=2.1)

    def test_context_limit_keeps_whole_chunks_and_their_citations(self):
        references = [
            RetrievedChunk("First chunk", "first.txt", 0, 0.1, "[1]"),
            RetrievedChunk("Second chunk is longer", "second.txt", 0, 0.2, "[2]"),
        ]
        context, included = prepare_retrieved_context(references, max_characters=60)
        self.assertLessEqual(len(context), 60)
        self.assertEqual([item.citation_id for item in included], ["[1]"])
        self.assertEqual(format_retrieved_context(references, 60), context)

    def test_chroma_persistence_and_search_with_mocked_embeddings(self):
        embedder = Mock()
        embedder.embed_documents.return_value = [[0.1, 0.2]]
        embedder.embed_query.return_value = [0.1, 0.2]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "guide.txt"
            path.write_text("Never share a one-time password.", encoding="utf-8")
            first = KnowledgeBase(
                persist_directory=Path(directory) / "chroma",
                collection_name="persistence_test",
                embedder=embedder,
            )
            second = None
            try:
                self.assertEqual(first.ingest_file(path), 1)

                second = KnowledgeBase(
                    persist_directory=Path(directory) / "chroma",
                    collection_name="persistence_test",
                    embedder=embedder,
                )
                results = second.search("one-time password")
            finally:
                if second is not None:
                    second.close()
                first.close()

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].text, "Never share a one-time password.")
        self.assertEqual(results[0].source, "guide.txt")


if __name__ == "__main__":
    unittest.main()
