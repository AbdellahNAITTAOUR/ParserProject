from app.services.embedding import EmbeddingError, EmbeddingService
from app.services.vector_store import SearchResult, VectorStore, VectorStoreError


class DocumentRetrievalError(Exception):
    """Raised when document search cannot be completed."""


class DocumentRetrievalService:
    """Embed a query and retrieve matching document chunks."""

    def __init__(self, embedding_service: EmbeddingService, vector_store: VectorStore) -> None:
        self._embedding_service = embedding_service
        self._vector_store = vector_store

    def search(
        self,
        query: str,
        limit: int,
        document_id: str | None = None,
        include_non_searchable: bool = False,
    ) -> list[SearchResult]:
        """Return the highest-scoring chunks for a natural-language query."""
        try:
            query_vector = self._embedding_service.embed_query(query)
        except EmbeddingError as error:
            raise DocumentRetrievalError(f"Query embedding failed: {error}") from error

        try:
            return self._vector_store.search(
                query_vector,
                limit=limit,
                document_id=document_id,
                include_non_searchable=include_non_searchable,
            )
        except VectorStoreError as error:
            raise DocumentRetrievalError(f"Vector search failed: {error}") from error
