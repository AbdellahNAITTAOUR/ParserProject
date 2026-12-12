import pytest

from app.services.document_retrieval import DocumentRetrievalError, DocumentRetrievalService
from app.services.embedding import EmbeddingError
from app.services.vector_store import SearchResult, VectorStoreError


class FakeEmbeddingService:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.queries: list[str] = []

    def embed_query(self, query: str) -> list[float]:
        self.queries.append(query)
        if self.error:
            raise self.error
        return [1.0, 0.0, 0.0]


class FakeVectorStore:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[tuple[list[float], int, str | None, bool]] = []

    def search(
        self,
        vector: list[float],
        limit: int,
        document_id: str | None,
        include_non_searchable: bool,
    ) -> list[SearchResult]:
        self.calls.append((vector, limit, document_id, include_non_searchable))
        if self.error:
            raise self.error
        return [
            SearchResult(
                chunk_id="chunk-1",
                document_id="document-42",
                filename="manual.pdf",
                section_headings=["Installation"],
                page_references=[1],
                original_text="Install the pump.",
                contextualized_text="Installation\nInstall the pump.",
                score=0.91,
            )
        ]


def test_retrieval_embeds_query_and_applies_document_filter() -> None:
    embedding_service = FakeEmbeddingService()
    vector_store = FakeVectorStore()
    service = DocumentRetrievalService(embedding_service, vector_store)

    results = service.search("How do I install the pump?", limit=3, document_id="document-42")

    assert [result.chunk_id for result in results] == ["chunk-1"]
    assert embedding_service.queries == ["How do I install the pump?"]
    assert vector_store.calls == [([1.0, 0.0, 0.0], 3, "document-42", False)]


def test_retrieval_can_include_non_searchable_chunks() -> None:
    vector_store = FakeVectorStore()

    DocumentRetrievalService(FakeEmbeddingService(), vector_store).search(
        "Where is the contents page?",
        limit=3,
        include_non_searchable=True,
    )

    assert vector_store.calls == [([1.0, 0.0, 0.0], 3, None, True)]


def test_retrieval_reports_query_embedding_failure() -> None:
    service = DocumentRetrievalService(
        FakeEmbeddingService(EmbeddingError("model unavailable")),
        FakeVectorStore(),
    )

    with pytest.raises(DocumentRetrievalError, match="Query embedding failed"):
        service.search("How do I install the pump?", limit=3)


def test_retrieval_reports_vector_search_failure() -> None:
    service = DocumentRetrievalService(
        FakeEmbeddingService(),
        FakeVectorStore(VectorStoreError("collection unavailable")),
    )

    with pytest.raises(DocumentRetrievalError, match="Vector search failed"):
        service.search("How do I install the pump?", limit=3)
