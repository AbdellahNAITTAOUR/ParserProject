from dataclasses import dataclass

from app.services.document_chunker import DocumentChunker, DocumentChunkingError
from app.services.document_hierarchy import DocumentHierarchyBuilder, DocumentHierarchyError
from app.services.document_parser import ParsedDocument
from app.services.document_processor import DocumentProcessingError, DocumentProcessor
from app.services.embedding import EmbeddingError, EmbeddingService
from app.services.vector_store import VectorStore, VectorStoreError
from app.services.section_aware_chunker import SectionAwareChunker


class DocumentIngestionError(Exception):
    """Raised when a document cannot be fully prepared or stored for retrieval."""


@dataclass(frozen=True)
class DocumentIngestionResult:
    """The stable identity and indexed chunk count for an ingestion request."""

    document_id: str
    filename: str
    chunk_count: int


class DocumentIngestionService:
    """Synchronously process, chunk, embed, and index one parsed document."""

    def __init__(
        self,
        processor: DocumentProcessor,
        chunker: DocumentChunker,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
        hierarchy_builder: DocumentHierarchyBuilder | None = None,
        section_aware_chunker: SectionAwareChunker | None = None,
    ) -> None:
        self._processor = processor
        self._chunker = chunker
        self._embedding_service = embedding_service
        self._vector_store = vector_store
        self._hierarchy_builder = hierarchy_builder
        self._section_aware_chunker = section_aware_chunker

    def ingest(
        self,
        parsed_document: ParsedDocument,
        filename: str,
        external_document_id: str | None = None,
        chunking_strategy: str = "flat",
    ) -> DocumentIngestionResult:
        """Index all chunks, only modifying storage after embedding succeeds."""
        try:
            processed_document = self._processor.process(
                parsed_document,
                filename=filename,
                external_document_id=external_document_id,
            )
        except DocumentProcessingError as error:
            raise DocumentIngestionError(f"Document processing failed: {error}") from error

        try:
            if chunking_strategy == "flat":
                chunks = self._chunker.chunk(processed_document)
            elif chunking_strategy == "hierarchical":
                if self._hierarchy_builder is None or self._section_aware_chunker is None:
                    raise DocumentIngestionError("Hierarchical chunking is not configured.")
                chunks = self._section_aware_chunker.chunk(self._hierarchy_builder.build(processed_document))
            else:
                raise DocumentIngestionError("The requested chunking strategy is not supported.")
        except (DocumentChunkingError, DocumentHierarchyError) as error:
            raise DocumentIngestionError(f"Document chunking failed: {error}") from error
        if not chunks:
            raise DocumentIngestionError("Document chunking produced no indexable chunks.")

        try:
            vectors = self._embedding_service.embed_document_chunks(chunks)
        except EmbeddingError as error:
            raise DocumentIngestionError(f"Document embedding failed: {error}") from error

        try:
            self._vector_store.replace_document(chunks, vectors)
        except VectorStoreError as error:
            raise DocumentIngestionError(
                "Vector storage failed; the document may be partially indexed. Retry the request."
            ) from error

        return DocumentIngestionResult(
            document_id=processed_document.metadata.document_id,
            filename=filename,
            chunk_count=len(chunks),
        )
