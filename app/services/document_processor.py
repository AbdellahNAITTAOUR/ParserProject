import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from app.services.document_parser import ParsedDocument


class DocumentProcessingError(Exception):
    """Raised when parsed content cannot be prepared for indexing."""


@dataclass(frozen=True)
class DocumentMetadata:
    """Stable document identity and provenance for downstream indexing."""

    document_id: str
    filename: str
    content_hash: str
    processed_at: datetime
    source_metadata: dict[str, Any]


@dataclass(frozen=True)
class ProcessedDocument:
    """Parsed structure and normalized content ready for chunking."""

    metadata: DocumentMetadata
    markdown: str
    document: dict[str, Any]
    docling_document: Any | None = None


class DocumentProcessor:
    """Prepare parsed documents without discarding their native structure."""

    def __init__(
        self,
        clock: Callable[[], datetime] | None = None,
        id_generator: Callable[[], UUID] | None = None,
    ) -> None:
        self._clock = clock or (lambda: datetime.now(UTC))
        self._id_generator = id_generator or uuid4

    def process(
        self,
        parsed_document: ParsedDocument,
        filename: str,
        external_document_id: str | None = None,
    ) -> ProcessedDocument:
        """Normalize export text and generate metadata for a parsed document."""
        normalized_markdown = self._normalize_markdown(parsed_document.markdown)
        if not normalized_markdown:
            raise DocumentProcessingError("The parsed document does not contain indexable content.")

        content_hash = self._content_hash(parsed_document.document)
        document_id = self._document_id(external_document_id)
        processed_at = self._utc_timestamp(self._clock())

        return ProcessedDocument(
            metadata=DocumentMetadata(
                document_id=document_id,
                filename=filename,
                content_hash=content_hash,
                processed_at=processed_at,
                source_metadata=self._extract_source_metadata(parsed_document.document),
            ),
            markdown=normalized_markdown,
            document=parsed_document.document,
            docling_document=parsed_document.docling_document,
        )

    @staticmethod
    def _normalize_markdown(markdown: str) -> str:
        return markdown.replace("\r\n", "\n").replace("\r", "\n").strip()

    @staticmethod
    def _content_hash(document: dict[str, Any]) -> str:
        canonical_document = json.dumps(
            document,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        return hashlib.sha256(canonical_document.encode("utf-8")).hexdigest()

    def _document_id(self, external_document_id: str | None) -> str:
        if external_document_id is not None and external_document_id.strip():
            return external_document_id.strip()
        return str(self._id_generator())

    @staticmethod
    def _utc_timestamp(timestamp: datetime) -> datetime:
        if timestamp.tzinfo is None:
            return timestamp.replace(tzinfo=UTC)
        return timestamp.astimezone(UTC)

    @staticmethod
    def _extract_source_metadata(document: dict[str, Any]) -> dict[str, Any]:
        metadata_keys = ("name", "origin", "schema_name", "version")
        return {key: document[key] for key in metadata_keys if document.get(key) is not None}
