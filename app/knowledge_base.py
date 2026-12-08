import hashlib
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from google.genai.errors import APIError
from google.genai import types
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.config import (
    CHROMA_PATH,
    GEMINI_EMBEDDING_MODEL,
    GEMINI_REQUEST_TIMEOUT_MS,
    MAX_CONTEXT_CHARACTERS,
    RETRIEVAL_MAX_DISTANCE,
    get_gemini_client,
)
from app.gemini_errors import GeminiAPIError

MAX_DOCUMENT_BYTES = 10 * 1024 * 1024
MAX_DOCUMENT_CHUNKS = 250
DEFAULT_CHUNK_SIZE = 1200
DEFAULT_CHUNK_OVERLAP = 150
EMBEDDING_BATCH_SIZE = 100
SUPPORTED_EXTENSIONS = {".pdf", ".txt"}
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    source: str
    chunk_index: int
    distance: float
    citation_id: str


def load_document(path: str | Path) -> tuple[str, str]:
    """Load a bounded UTF-8 text or PDF file and return its text and safe source name."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Knowledge document not found: {file_path}")
    if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError("Only .txt and .pdf knowledge documents are supported.")
    if file_path.stat().st_size > MAX_DOCUMENT_BYTES:
        raise ValueError("Knowledge document exceeds the 10 MiB size limit.")

    if file_path.suffix.lower() == ".txt":
        try:
            text = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("Text documents must use UTF-8 encoding.") from exc
    else:
        reader = PdfReader(str(file_path), strict=False)
        if reader.is_encrypted:
            raise ValueError("Encrypted PDFs are not supported.")
        text = "\n".join(page.extract_text() or "" for page in reader.pages)

    text = text.strip()
    if not text:
        raise ValueError("No readable text was found in the document.")
    return text, file_path.name


def split_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split text into bounded overlapping chunks, preferring word boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )
    return [
        chunk
        for chunk in splitter.split_text(text.strip())
        if chunk.strip()
    ]


class GeminiEmbedder:
    """Generate Gemini embeddings; calls are made only when embedding methods run."""

    def __init__(self, client: Any | None = None, model: str = GEMINI_EMBEDDING_MODEL):
        self._client = client
        self.model = model

    @property
    def client(self):
        if self._client is None:
            self._client = get_gemini_client()
        return self._client

    def _embed(
        self,
        texts: list[str],
        task_type: str,
        request_id: str = "untracked",
    ) -> list[list[float]]:
        if not texts:
            return []

        started = time.monotonic()
        logger.info(
            "request_id=%s gemini operation=embedding event=started "
            "task_type=%s input_count=%d",
            request_id,
            task_type,
            len(texts),
        )
        vectors: list[list[float]] = []
        try:
            for offset in range(0, len(texts), EMBEDDING_BATCH_SIZE):
                batch = texts[offset : offset + EMBEDDING_BATCH_SIZE]
                response = self.client.models.embed_content(
                    model=self.model,
                    contents=batch,
                    config=types.EmbedContentConfig(task_type=task_type),
                )
                embeddings = getattr(response, "embeddings", None) or []
                if len(embeddings) != len(batch):
                    raise ValueError("Gemini returned an unexpected number of embeddings.")
                for embedding in embeddings:
                    values = getattr(embedding, "values", None)
                    if not values:
                        raise ValueError("Gemini returned an empty embedding.")
                    vectors.append(list(values))
        except ValueError as exc:
            logger.error(
                "request_id=%s gemini operation=embedding event=failed "
                "error_type=%s",
                request_id,
                type(exc).__name__,
            )
            raise
        except httpx.TimeoutException as exc:
            logger.error(
                "request_id=%s gemini operation=embedding event=timed_out "
                "error_type=%s",
                request_id,
                type(exc).__name__,
            )
            raise TimeoutError(
                f"Gemini embedding timed out after {GEMINI_REQUEST_TIMEOUT_MS} ms."
            ) from exc
        except APIError as exc:
            error = GeminiAPIError(exc)
            logger.error(
                "request_id=%s gemini operation=embedding event=failed "
                "provider_http_status=%d provider_status=%s provider_message=%s",
                request_id,
                error.http_status,
                error.provider_status,
                error.provider_message,
            )
            raise error from exc
        except Exception as exc:
            logger.error(
                "request_id=%s gemini operation=embedding event=failed "
                "error_type=%s",
                request_id,
                type(exc).__name__,
            )
            raise RuntimeError(f"Gemini embedding request failed: {exc}") from exc
        logger.info(
            "request_id=%s gemini operation=embedding event=completed elapsed_ms=%d",
            request_id,
            int((time.monotonic() - started) * 1000),
        )
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(
        self,
        query: str,
        request_id: str = "untracked",
    ) -> list[float]:
        vectors = self._embed([query], "RETRIEVAL_QUERY", request_id=request_id)
        if not vectors:
            raise ValueError("Gemini returned no query embedding.")
        return vectors[0]


class KnowledgeBase:
    """Local persistent Chroma store backed by Gemini embeddings."""

    def __init__(
        self,
        persist_directory: str | Path = CHROMA_PATH,
        collection_name: str = "scamshield_knowledge",
        embedder: GeminiEmbedder | None = None,
        collection: Any | None = None,
    ):
        self.embedder = embedder or GeminiEmbedder()
        self.client = None
        if collection is None:
            import chromadb

            self.client = chromadb.PersistentClient(path=str(persist_directory))
            collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        self.collection = collection

    def close(self) -> None:
        """Close the persistent Chroma client and release its local database files."""
        if self.client is not None:
            self.client.close()
            self.client = None

    def ingest_file(
        self,
        path: str | Path,
        source_name: str | None = None,
    ) -> int:
        text, loaded_source = load_document(path)
        source = (
            Path(source_name.replace("\\", "/")).name
            if source_name is not None
            else loaded_source
        )
        if not source or source in {".", ".."}:
            raise ValueError("Knowledge source name must be a valid filename.")
        chunks = split_text(text)
        if len(chunks) > MAX_DOCUMENT_CHUNKS:
            raise ValueError(
                f"Document exceeds the {MAX_DOCUMENT_CHUNKS}-chunk embedding limit."
            )
        embeddings = self.embedder.embed_documents(chunks)
        if len(embeddings) != len(chunks):
            raise ValueError("Embedding count did not match the document chunk count.")

        ids = [
            hashlib.sha256(f"{source}\0{index}\0{chunk}".encode("utf-8")).hexdigest()
            for index, chunk in enumerate(chunks)
        ]
        self.collection.delete(where={"source": source})
        self.collection.upsert(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=[
                {"source": source, "chunk_index": index}
                for index in range(len(chunks))
            ],
        )
        return len(chunks)

    def search(
        self,
        query: str,
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
        max_distance: float | None = RETRIEVAL_MAX_DISTANCE,
        request_id: str = "untracked",
    ) -> list[RetrievedChunk]:
        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        if max_distance is not None and not 0 <= max_distance <= 2:
            raise ValueError("Cosine max_distance must be between 0 and 2.")
        started = time.monotonic()
        logger.info(
            "request_id=%s rag_retrieval event=started query_characters=%d",
            request_id,
            len(query),
        )
        try:
            document_count = self.collection.count()
            if document_count == 0:
                logger.info(
                    "request_id=%s rag_retrieval event=completed "
                    "result_count=0 elapsed_ms=%d",
                    request_id,
                    int((time.monotonic() - started) * 1000),
                )
                return []

            query_embedding = self.embedder.embed_query(
                query,
                request_id=request_id,
            )
            query_options = {
                "query_embeddings": [query_embedding],
                "n_results": min(top_k, document_count),
                "include": ["documents", "metadatas", "distances"],
            }
            if metadata_filter:
                query_options["where"] = metadata_filter
            matches = self.collection.query(**query_options)
        except Exception as exc:
            logger.error(
                "request_id=%s rag_retrieval event=failed error_type=%s",
                request_id,
                type(exc).__name__,
            )
            raise
        documents = matches.get("documents", [[]])[0]
        metadatas = matches.get("metadatas", [[]])[0]
        distances = matches.get("distances", [[]])[0]
        results = []
        for document, metadata, distance in zip(documents, metadatas, distances):
            distance = float(distance)
            if max_distance is not None and distance > max_distance:
                continue
            results.append(
                RetrievedChunk(
                    text=document,
                    source=metadata["source"],
                    chunk_index=int(metadata["chunk_index"]),
                    distance=distance,
                    citation_id="",
                )
            )
        results = [
            RetrievedChunk(
                text=result.text,
                source=result.source,
                chunk_index=result.chunk_index,
                distance=result.distance,
                citation_id=f"[{index}]",
            )
            for index, result in enumerate(results, start=1)
        ]
        logger.info(
            "request_id=%s rag_retrieval event=completed result_count=%d "
            "elapsed_ms=%d",
            request_id,
            len(results),
            int((time.monotonic() - started) * 1000),
        )
        return results


def prepare_retrieved_context(
    results: list[RetrievedChunk],
    max_characters: int = MAX_CONTEXT_CHARACTERS,
) -> tuple[str, list[RetrievedChunk]]:
    """Keep whole chunks within a context budget and return exactly the included sources."""
    if max_characters <= 0:
        raise ValueError("max_characters must be greater than zero.")

    selected: list[RetrievedChunk] = []
    sections: list[str] = []
    used = 0
    for result in results:
        section = (
            f"{result.citation_id} Source: {result.source} "
            f"(chunk {result.chunk_index + 1})\n{result.text}"
        )
        added = len(section) + (2 if sections else 0)
        if used + added > max_characters:
            continue
        sections.append(section)
        selected.append(result)
        used += added
    return "\n\n".join(sections), selected


def format_retrieved_context(
    results: list[RetrievedChunk],
    max_characters: int = MAX_CONTEXT_CHARACTERS,
) -> str:
    """Format retrieved evidence without exceeding the configured context budget."""
    context, _ = prepare_retrieved_context(results, max_characters)
    return context
