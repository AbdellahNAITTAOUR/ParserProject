from collections.abc import Iterator
from pathlib import Path
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from app.api.routes.documents import get_document_parser
from app.core.config import Settings, get_settings
from app.main import app
from app.services.document_chunker import DocumentChunk
from app.services.document_parser import ParsedDocument
from app.services.document_ingestion import DocumentIngestionError, DocumentIngestionResult
from app.models.hierarchy import DocumentHierarchy, DocumentSection, SectionContent, SectionMetadata
from app.services.document_hierarchy import DocumentHierarchyError
from app.services.document_retrieval import DocumentRetrievalError
from app.services.vector_store import SearchResult


class FakeDocumentParser:
    def __init__(self) -> None:
        self.source_paths: list[Path] = []

    def parse(self, source_path: Path) -> ParsedDocument:
        self.source_paths.append(source_path)
        return ParsedDocument(
            markdown="# Installation\n\nUse the service.",
            document={"body": {"children": []}, "pages": {"1": {}}},
        )


class FakeDocumentChunker:
    @staticmethod
    def chunk(_: object) -> list[DocumentChunk]:
        return [
            DocumentChunk(
                document_id="external-42",
                chunk_id="chunk-1",
                chunk_index=0,
                filename="manual.pdf",
                section_headings=["Installation"],
                page_references=[1],
                original_text="Install the equipment.",
                contextualized_text="Installation\nInstall the equipment.",
                token_count=4,
            )
        ]


class FakeDocumentIngestionService:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.strategies: list[str] = []

    def ingest(
        self,
        _: ParsedDocument,
        filename: str,
        external_document_id: str | None,
        chunking_strategy: str = "flat",
    ) -> DocumentIngestionResult:
        self.strategies.append(chunking_strategy)
        if self.error:
            raise self.error
        return DocumentIngestionResult(
            document_id=external_document_id or "generated-document-id",
            filename=filename,
            chunk_count=2,
        )


class FakeDocumentRetrievalService:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[tuple[str, int, str | None, bool]] = []

    def search(
        self,
        query: str,
        limit: int,
        document_id: str | None,
        include_non_searchable: bool = False,
    ) -> list[SearchResult]:
        self.calls.append((query, limit, document_id, include_non_searchable))
        if self.error:
            raise self.error
        return [
            SearchResult(
                chunk_id="chunk-1",
                document_id="document-42",
                filename="manual.pdf",
                section_headings=["Installation"],
                page_references=[1],
                original_text="Install the equipment.",
                contextualized_text="Installation\nInstall the equipment.",
                score=0.91,
            )
        ]


class FakeDocumentHierarchyBuilder:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error

    def build(self, _: object) -> DocumentHierarchy:
        if self.error:
            raise self.error
        return DocumentHierarchy(
            document_id="external-42",
            filename="manual.pdf",
            title="Technical Manual",
            sections=[
                DocumentSection(
                    section_id="section-1",
                    document_id="external-42",
                    title="Installation",
                    level=1,
                    heading_path=["Installation"],
                    content=[
                        SectionContent(
                            content_type="text",
                            text="Install the equipment.",
                            page_references=[1],
                        )
                    ],
                    metadata=SectionMetadata(page_references=[1], token_count=3, section_index=0),
                )
            ],
            source_metadata={"origin": {"filename": "manual.pdf"}},
        )


class FakeSectionAwareChunker:
    @staticmethod
    def chunk(_: DocumentHierarchy) -> list[DocumentChunk]:
        return [
            DocumentChunk(
                document_id="external-42",
                chunk_id="section-chunk-1",
                chunk_index=0,
                filename="manual.pdf",
                section_headings=["Requirements", "Materials"],
                page_references=[2],
                original_text="Use corrosion resistant steel.",
                contextualized_text="Requirements\n> Materials\n\nUse corrosion resistant steel.",
                token_count=7,
                section_id="section-materials",
                parent_section_id="section-requirements",
                section_title="Materials",
                section_level=2,
                heading_path=["Requirements", "Materials"],
                section_chunk_index=0,
            )
        ]


@pytest.fixture
def client_and_parser() -> Iterator[tuple[TestClient, FakeDocumentParser]]:
    parser = FakeDocumentParser()
    app.dependency_overrides[get_document_parser] = lambda: parser
    yield TestClient(app), parser
    app.dependency_overrides.clear()


def test_parse_endpoint_returns_structured_docling_exports(
    client_and_parser: tuple[TestClient, FakeDocumentParser],
) -> None:
    client, parser = client_and_parser

    response = client.post(
        "/api/v1/documents/parse",
        data={"external_document_id": "parse-document-42"},
        files={"file": ("manual.PDF", b"%PDF-1.7", "application/pdf")},
    )

    assert response.status_code == 200
    assert response.json() == {
        "document_id": "parse-document-42",
        "filename": "manual.PDF",
        "markdown": "# Installation\n\nUse the service.",
        "document": {"body": {"children": []}, "pages": {"1": {}}},
    }
    assert parser.source_paths[0].suffix == ".pdf"
    assert not parser.source_paths[0].exists()


def test_parse_endpoint_rejects_unsupported_file_type(
    client_and_parser: tuple[TestClient, FakeDocumentParser],
) -> None:
    client, _ = client_and_parser

    response = client.post(
        "/api/v1/documents/parse",
        files={"file": ("notes.txt", b"notes", "text/plain")},
    )

    assert response.status_code == 415
    assert response.json()["detail"] == "Only PDF and DOCX documents are supported."


def test_parse_endpoint_generates_a_uuid_when_no_external_id_is_supplied(
    client_and_parser: tuple[TestClient, FakeDocumentParser],
) -> None:
    client, _ = client_and_parser

    response = client.post(
        "/api/v1/documents/parse",
        files={"file": ("manual.pdf", b"%PDF-1.7", "application/pdf")},
    )

    assert response.status_code == 200
    UUID(response.json()["document_id"])


def test_parse_endpoint_rejects_file_larger_than_configured_limit(
    client_and_parser: tuple[TestClient, FakeDocumentParser],
) -> None:
    client, _ = client_and_parser
    app.dependency_overrides[get_settings] = lambda: Settings(max_upload_size_bytes=3)

    response = client.post(
        "/api/v1/documents/parse",
        files={"file": ("manual.pdf", b"%PDF", "application/pdf")},
    )

    assert response.status_code == 413
    assert response.json()["detail"] == "The uploaded document exceeds the configured maximum size."


def test_chunk_endpoint_returns_inspectable_chunks(
    client_and_parser: tuple[TestClient, FakeDocumentParser],
) -> None:
    from app.api.routes.documents import get_document_chunker

    client, _ = client_and_parser
    app.dependency_overrides[get_document_chunker] = FakeDocumentChunker

    response = client.post(
        "/api/v1/documents/chunk",
        data={"external_document_id": "external-42"},
        files={"file": ("manual.pdf", b"%PDF-1.7", "application/pdf")},
    )

    assert response.status_code == 200
    assert response.json() == {
        "document_id": "external-42",
        "filename": "manual.pdf",
        "strategy": "flat",
        "chunks": [
            {
                "document_id": "external-42",
                "chunk_id": "chunk-1",
                "chunk_index": 0,
                "filename": "manual.pdf",
                "section_headings": ["Installation"],
                "page_references": [1],
                    "original_text": "Install the equipment.",
                    "contextualized_text": "Installation\nInstall the equipment.",
                    "token_count": 4,
                    "section_id": None,
                    "parent_section_id": None,
                    "section_title": None,
                    "section_level": None,
                    "heading_path": [],
                    "section_chunk_index": None,
                    "section_type": "content",
                    "is_searchable": True,
                }
        ],
    }


def test_index_endpoint_returns_indexing_result(
    client_and_parser: tuple[TestClient, FakeDocumentParser],
) -> None:
    from app.api.routes.documents import get_document_ingestion_service

    client, _ = client_and_parser
    ingestion_service = FakeDocumentIngestionService()
    app.dependency_overrides[get_document_ingestion_service] = lambda: ingestion_service

    response = client.post(
        "/api/v1/documents/index",
        data={"external_document_id": "external-42"},
        files={"file": ("manual.pdf", b"%PDF-1.7", "application/pdf")},
    )

    assert response.status_code == 200
    assert response.json() == {
        "document_id": "external-42",
        "filename": "manual.pdf",
        "chunk_count": 2,
    }
    assert ingestion_service.strategies == ["flat"]


def test_index_endpoint_reports_vector_store_partial_failure(
    client_and_parser: tuple[TestClient, FakeDocumentParser],
) -> None:
    from app.api.routes.documents import get_document_ingestion_service

    client, _ = client_and_parser
    app.dependency_overrides[get_document_ingestion_service] = lambda: FakeDocumentIngestionService(
        DocumentIngestionError("Vector storage failed; the document may be partially indexed. Retry the request.")
    )

    response = client.post(
        "/api/v1/documents/index",
        files={"file": ("manual.pdf", b"%PDF-1.7", "application/pdf")},
    )

    assert response.status_code == 502
    assert response.json()["detail"] == "Vector storage failed; the document may be partially indexed. Retry the request."


def test_search_endpoint_returns_filtered_semantic_results(
    client_and_parser: tuple[TestClient, FakeDocumentParser],
) -> None:
    from app.api.routes.documents import get_document_retrieval_service

    client, _ = client_and_parser
    retrieval_service = FakeDocumentRetrievalService()
    app.dependency_overrides[get_document_retrieval_service] = lambda: retrieval_service

    response = client.get(
        "/api/v1/documents/search",
        params={"query": "How do I install the equipment?", "limit": 3, "document_id": "document-42"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "query": "How do I install the equipment?",
        "results": [
            {
                "chunk_id": "chunk-1",
                "document_id": "document-42",
                "filename": "manual.pdf",
                "section_headings": ["Installation"],
                "page_references": [1],
                "original_text": "Install the equipment.",
                    "contextualized_text": "Installation\nInstall the equipment.",
                    "score": 0.91,
                    "section_id": None,
                    "parent_section_id": None,
                    "section_title": None,
                    "section_level": None,
                    "heading_path": None,
                    "section_chunk_index": None,
                    "section_type": "content",
                    "is_searchable": True,
            }
        ],
    }
    assert retrieval_service.calls == [("How do I install the equipment?", 3, "document-42", False)]


def test_search_endpoint_can_include_non_searchable_chunks(
    client_and_parser: tuple[TestClient, FakeDocumentParser],
) -> None:
    from app.api.routes.documents import get_document_retrieval_service

    client, _ = client_and_parser
    retrieval_service = FakeDocumentRetrievalService()
    app.dependency_overrides[get_document_retrieval_service] = lambda: retrieval_service

    response = client.get(
        "/api/v1/documents/search",
        params={"query": "Show the contents", "include_non_searchable": "true"},
    )

    assert response.status_code == 200
    assert retrieval_service.calls == [("Show the contents", 5, None, True)]


def test_search_endpoint_validates_query_and_limit(
    client_and_parser: tuple[TestClient, FakeDocumentParser],
) -> None:
    from app.api.routes.documents import get_document_retrieval_service

    client, _ = client_and_parser
    app.dependency_overrides[get_document_retrieval_service] = lambda: FakeDocumentRetrievalService()

    response = client.get("/api/v1/documents/search", params={"query": "", "limit": 101})

    assert response.status_code == 422


def test_search_endpoint_reports_retrieval_failure(
    client_and_parser: tuple[TestClient, FakeDocumentParser],
) -> None:
    from app.api.routes.documents import get_document_retrieval_service

    client, _ = client_and_parser
    app.dependency_overrides[get_document_retrieval_service] = lambda: FakeDocumentRetrievalService(
        DocumentRetrievalError("Vector search failed: collection unavailable")
    )

    response = client.get("/api/v1/documents/search", params={"query": "How do I install it?"})

    assert response.status_code == 502
    assert response.json()["detail"] == "Vector search failed: collection unavailable"


def test_chunk_endpoint_supports_hierarchical_strategy(
    client_and_parser: tuple[TestClient, FakeDocumentParser],
) -> None:
    from app.api.routes.documents import get_document_hierarchy_builder, get_section_aware_chunker

    client, _ = client_and_parser
    app.dependency_overrides[get_document_hierarchy_builder] = lambda: FakeDocumentHierarchyBuilder()
    app.dependency_overrides[get_section_aware_chunker] = FakeSectionAwareChunker

    response = client.post(
        "/api/v1/documents/chunk",
        data={"external_document_id": "external-42", "strategy": "hierarchical"},
        files={"file": ("manual.pdf", b"%PDF-1.7", "application/pdf")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["strategy"] == "hierarchical"
    assert body["chunks"][0]["section_id"] == "section-materials"
    assert body["chunks"][0]["heading_path"] == ["Requirements", "Materials"]


def test_hierarchy_endpoint_returns_section_tree_without_indexing(
    client_and_parser: tuple[TestClient, FakeDocumentParser],
) -> None:
    from app.api.routes.documents import get_document_hierarchy_builder

    client, _ = client_and_parser
    app.dependency_overrides[get_document_hierarchy_builder] = lambda: FakeDocumentHierarchyBuilder()

    response = client.post(
        "/api/v1/documents/hierarchy",
        data={"external_document_id": "external-42"},
        files={"file": ("manual.pdf", b"%PDF-1.7", "application/pdf")},
    )

    assert response.status_code == 200
    assert response.json() == {
        "document_id": "external-42",
        "filename": "manual.pdf",
        "title": "Technical Manual",
        "section_count": 1,
        "source_metadata": {"origin": {"filename": "manual.pdf"}},
        "warnings": [],
        "sections": [
            {
                "section_id": "section-1",
                "document_id": "external-42",
                "parent_id": None,
                "title": "Installation",
                "level": 1,
                "heading_path": ["Installation"],
                "content": [
                    {
                        "content_type": "text",
                        "text": "Install the equipment.",
                        "page_references": [1],
                    }
                ],
                    "children": [],
                    "metadata": {"page_references": [1], "token_count": 3, "section_index": 0},
                    "section_type": "content",
                    "is_searchable": True,
                }
        ],
    }


def test_hierarchy_endpoint_maps_hierarchy_errors_to_unprocessable_entity(
    client_and_parser: tuple[TestClient, FakeDocumentParser],
) -> None:
    from app.api.routes.documents import get_document_hierarchy_builder

    client, _ = client_and_parser
    app.dependency_overrides[get_document_hierarchy_builder] = lambda: FakeDocumentHierarchyBuilder(
        DocumentHierarchyError("The native Docling document is required for hierarchy extraction.")
    )

    response = client.post(
        "/api/v1/documents/hierarchy",
        files={"file": ("manual.pdf", b"%PDF-1.7", "application/pdf")},
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "The native Docling document is required for hierarchy extraction."
