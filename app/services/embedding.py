from functools import lru_cache
from typing import Any, Sequence

from sentence_transformers import SentenceTransformer

from app.services.document_chunker import DocumentChunk


class EmbeddingError(Exception):
    """Raised when an embedding model cannot produce valid vectors."""


class EmbeddingService:
    """Generate normalized E5 document and query embeddings in batches."""

    def __init__(
        self,
        embedding_model: str,
        batch_size: int = 32,
        model: SentenceTransformer | Any | None = None,
    ) -> None:
        self._model = model or SentenceTransformer(embedding_model)
        self._batch_size = batch_size
        self.dimension = self._model.get_embedding_dimension()
        if self.dimension is None or self.dimension <= 0:
            raise EmbeddingError("The embedding model does not report a valid vector dimension.")

    def embed_document_chunks(self, chunks: Sequence[DocumentChunk]) -> list[list[float]]:
        """Embed contextualized chunks with the E5 passage prefix."""
        return self._embed([f"passage: {chunk.contextualized_text}" for chunk in chunks])

    def embed_passages(self, passages: Sequence[str]) -> list[list[float]]:
        """Embed passage text with the E5 document prefix."""
        return self._embed([f"passage: {passage}" for passage in passages])

    def embed_query(self, query: str) -> list[float]:
        """Embed a query with the E5 query prefix."""
        vectors = self._embed([f"query: {query}"])
        return vectors[0]

    def _embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []

        embeddings = self._model.encode(
            list(texts),
            batch_size=self._batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        vectors = [[float(value) for value in embedding] for embedding in embeddings]
        if any(len(vector) != self.dimension for vector in vectors):
            raise EmbeddingError("The embedding model returned a vector with an unexpected dimension.")
        return vectors


@lru_cache
def get_embedding_service(embedding_model: str, batch_size: int) -> EmbeddingService:
    """Return the process-wide service instance for a configured embedding model."""
    return EmbeddingService(embedding_model=embedding_model, batch_size=batch_size)
