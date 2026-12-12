from datetime import UTC, datetime
from uuid import UUID

import pytest

from app.services.document_parser import ParsedDocument
from app.services.document_processor import DocumentProcessingError, DocumentProcessor


def test_processor_generates_uuid_metadata_and_preserves_structure() -> None:
    document = {
        "origin": {"filename": "manual.pdf", "mimetype": "application/pdf"},
        "body": {"children": [{"text": "Keep this table and formula: E = mc^2"}]},
        "pages": {"1": {"size": {"width": 612, "height": 792}}},
    }
    parsed_document = ParsedDocument(markdown="\r\n# Manual\r\n\r\nE = mc^2\r\n", document=document)
    processor = DocumentProcessor(
        clock=lambda: datetime(2026, 12, 11, 9, 30),
        id_generator=lambda: UUID("12345678-1234-5678-1234-567812345678"),
    )

    processed_document = processor.process(parsed_document, filename="manual.pdf")

    assert processed_document.markdown == "# Manual\n\nE = mc^2"
    assert processed_document.document is document
    assert processed_document.metadata.content_hash == (
        "64bb214f20107f651bdc808b95f2d65d6503b7d50f5a76076e9a3b60a74e098e"
    )
    assert processed_document.metadata.document_id == "12345678-1234-5678-1234-567812345678"
    assert processed_document.metadata.processed_at == datetime(2026, 12, 11, 9, 30, tzinfo=UTC)
    assert processed_document.metadata.source_metadata == {
        "origin": {"filename": "manual.pdf", "mimetype": "application/pdf"}
    }


def test_processor_hash_is_independent_of_dictionary_key_order() -> None:
    first_document = ParsedDocument(markdown="Content", document={"body": {}, "pages": {}})
    second_document = ParsedDocument(markdown="Content", document={"pages": {}, "body": {}})
    processor = DocumentProcessor(clock=lambda: datetime(2026, 12, 11, tzinfo=UTC))

    first_processed = processor.process(first_document, filename="first.pdf")
    second_processed = processor.process(second_document, filename="second.pdf")

    assert first_processed.metadata.content_hash == second_processed.metadata.content_hash
    assert first_processed.metadata.document_id != second_processed.metadata.document_id
    UUID(first_processed.metadata.document_id)
    UUID(second_processed.metadata.document_id)


def test_processor_uses_supplied_external_document_id() -> None:
    parsed_document = ParsedDocument(markdown="Content", document={"body": {}})
    processor = DocumentProcessor(clock=lambda: datetime(2026, 12, 11, tzinfo=UTC))

    processed_document = processor.process(
        parsed_document,
        filename="manual.docx",
        external_document_id="aspnet-document-42",
    )

    assert processed_document.metadata.document_id == "aspnet-document-42"


@pytest.mark.parametrize("external_document_id", ["", "   "])
def test_processor_generates_uuid_for_empty_external_document_id(external_document_id: str) -> None:
    parsed_document = ParsedDocument(markdown="Content", document={"body": {}})

    processed_document = DocumentProcessor().process(
        parsed_document,
        filename="manual.docx",
        external_document_id=external_document_id,
    )

    UUID(processed_document.metadata.document_id)


def test_processor_rejects_document_without_indexable_content() -> None:
    parsed_document = ParsedDocument(markdown=" \r\n\t ", document={"body": {}})

    with pytest.raises(DocumentProcessingError, match="does not contain indexable content"):
        DocumentProcessor().process(parsed_document, filename="empty.pdf")
