from datetime import UTC, datetime

import pytest

from app.services.document_chunker import DocumentChunk
from app.services.document_ingestion import DocumentIngestionError, DocumentIngestionService
from app.services.document_parser import ParsedDocument
from app.services.document_processor import DocumentMetadata, ProcessedDocument
from app.services.embedding import EmbeddingError
from app.services.vector_store import VectorStoreError
from app.models.hierarchy import DocumentHierarchy


def _chunk() -> DocumentChunk:
    return DocumentChunk(
        document_id="document-42",
        chunk_id="chunk-1",
        chunk_index=0,
        filename="manual.pdf",
        section_headings=["Installation"],
        page_references=[1],
        original_text="Install the pump.",
        contextualized_text="Installation\nInstall the pump.",
        token_count=4,
    )


def _processed_document() -> ProcessedDocument:
    return ProcessedDocument(
        metadata=DocumentMetadata(
            document_id="document-42",
            filename="manual.pdf",
            content_hash="hash",
            processed_at=datetime(2026, 12, 11, tzinfo=UTC),
            source_metadata={},
        ),
        markdown="# Installation",
        document={},
        docling_document=object(),
    )


class FakeProcessor:
    @staticmethod
    def process(_: ParsedDocument, filename: str, external_document_id: str | None) -> ProcessedDocument:
        assert filename == "manual.pdf"
        assert external_document_id == "document-42"
        return _processed_document()


class FakeChunker:
    @staticmethod
    def chunk(_: ProcessedDocument) -> list[DocumentChunk]:
        return [_chunk()]


class FakeEmbeddingService:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error

    def embed_document_chunks(self, chunks: list[DocumentChunk]) -> list[list[float]]:
        if self.error:
            raise self.error
        assert chunks == [_chunk()]
        return [[1.0, 0.0, 0.0]]


class FakeVectorStore:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[tuple[list[DocumentChunk], list[list[float]]]] = []

    def replace_document(self, chunks: list[DocumentChunk], vectors: list[list[float]]) -> None:
        self.calls.append((chunks, vectors))
        if self.error:
            raise self.error


class FakeHierarchyBuilder:
    @staticmethod
    def build(_: ProcessedDocument) -> DocumentHierarchy:
        return DocumentHierarchy(document_id="document-42", filename="manual.pdf")


class FakeSectionAwareChunker:
    @staticmethod
    def chunk(_: DocumentHierarchy) -> list[DocumentChunk]:
        return [_chunk()]


def _service(embedding_error: Exception | None = None, storage_error: Exception | None = None) -> tuple[
    DocumentIngestionService, FakeVectorStore
]:
    vector_store = FakeVectorStore(storage_error)
    return (
        DocumentIngestionService(FakeProcessor(), FakeChunker(), FakeEmbeddingService(embedding_error), vector_store),
        vector_store,
    )


def test_ingestion_processes_embeds_and_replaces_document() -> None:
    service, vector_store = _service()

    result = service.ingest(ParsedDocument(markdown="unused", document={}), "manual.pdf", "document-42")

    assert result.document_id == "document-42"
    assert result.filename == "manual.pdf"
    assert result.chunk_count == 1
    assert vector_store.calls == [([_chunk()], [[1.0, 0.0, 0.0]])]


def test_ingestion_does_not_mutate_storage_when_embedding_fails() -> None:
    service, vector_store = _service(embedding_error=EmbeddingError("model unavailable"))

    with pytest.raises(DocumentIngestionError, match="Document embedding failed"):
        service.ingest(ParsedDocument(markdown="unused", document={}), "manual.pdf", "document-42")

    assert vector_store.calls == []


def test_ingestion_reports_possible_partial_indexing_after_storage_failure() -> None:
    service, vector_store = _service(storage_error=VectorStoreError("connection reset"))

    with pytest.raises(DocumentIngestionError, match="may be partially indexed"):
        service.ingest(ParsedDocument(markdown="unused", document={}), "manual.pdf", "document-42")

    assert len(vector_store.calls) == 1


def test_ingestion_uses_section_aware_chunker_for_hierarchical_strategy() -> None:
    vector_store = FakeVectorStore()
    service = DocumentIngestionService(
        FakeProcessor(),
        FakeChunker(),
        FakeEmbeddingService(),
        vector_store,
        FakeHierarchyBuilder(),
        FakeSectionAwareChunker(),
    )

    result = service.ingest(
        ParsedDocument(markdown="unused", document={}),
        "manual.pdf",
        "document-42",
        chunking_strategy="hierarchical",
    )

    assert result.chunk_count == 1
    assert vector_store.calls == [([_chunk()], [[1.0, 0.0, 0.0]])]
