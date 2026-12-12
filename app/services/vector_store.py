from dataclasses import dataclass
from typing import Any, Sequence
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

from app.models.hierarchy import SectionType
from app.services.document_chunker import DocumentChunk


class VectorStoreError(Exception):
    """Raised when Qdrant storage operations cannot be completed safely."""


@dataclass(frozen=True)
class SearchResult:
    """A vector search hit and its payload metadata."""

    chunk_id: str
    document_id: str
    filename: str
    section_headings: list[str]
    page_references: list[int]
    original_text: str
    contextualized_text: str
    score: float
    section_id: str | None = None
    parent_section_id: str | None = None
    section_title: str | None = None
    section_level: int | None = None
    heading_path: list[str] | None = None
    section_chunk_index: int | None = None
    section_type: SectionType = SectionType.CONTENT
    is_searchable: bool = True


class VectorStore:
    """Manage Qdrant collections and chunk vectors for search."""

    def __init__(
        self,
        collection_name: str,
        vector_dimension: int,
        url: str | None = None,
        api_key: str | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        self._collection_name = collection_name
        self._vector_dimension = vector_dimension
        self._client = client or QdrantClient(url=url, api_key=api_key)

    def initialize_collection(self) -> None:
        """Create the cosine collection if it does not already exist."""
        if not self._client.collection_exists(self._collection_name):
            self._client.create_collection(
                collection_name=self._collection_name,
                vectors_config=models.VectorParams(
                    size=self._vector_dimension,
                    distance=models.Distance.COSINE,
                ),
            )
            return

        collection = self._client.get_collection(self._collection_name)
        vectors = collection.config.params.vectors
        if not isinstance(vectors, models.VectorParams):
            raise VectorStoreError("The collection must use a single unnamed vector configuration.")
        if vectors.size != self._vector_dimension or vectors.distance != models.Distance.COSINE:
            raise VectorStoreError("The existing collection does not match the required cosine vector schema.")

    def replace_document(self, chunks: Sequence[DocumentChunk], vectors: Sequence[Sequence[float]]) -> None:
        """Replace all vectors for one document so obsolete chunks cannot remain."""
        if not chunks:
            return
        document_ids = {chunk.document_id for chunk in chunks}
        if len(document_ids) != 1:
            raise VectorStoreError("All chunks in a replacement batch must belong to one document.")

        self._validate_vectors(chunks, vectors)
        self.initialize_collection()
        self.delete_document(chunks[0].document_id)
        self.upsert_chunks(chunks, vectors)

    def upsert_chunks(self, chunks: Sequence[DocumentChunk], vectors: Sequence[Sequence[float]]) -> None:
        """Insert or update chunks using deterministic Qdrant point IDs."""
        self._validate_vectors(chunks, vectors)
        if not chunks:
            return

        self.initialize_collection()
        points = [
            models.PointStruct(
                id=self._point_id(chunk.chunk_id),
                vector=list(vector),
                payload=self._payload(chunk),
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        self._client.upsert(collection_name=self._collection_name, points=points, wait=True)

    def search(
        self,
        query_vector: Sequence[float],
        limit: int,
        document_id: str | None = None,
        include_non_searchable: bool = False,
    ) -> list[SearchResult]:
        """Search cosine-similar chunks, optionally within one source document."""
        if len(query_vector) != self._vector_dimension:
            raise VectorStoreError("The query vector has an unexpected dimension.")
        if limit <= 0:
            raise VectorStoreError("The search limit must be greater than zero.")

        self.initialize_collection()
        query_filter = self._search_filter(document_id, include_non_searchable)
        response = self._client.query_points(
            collection_name=self._collection_name,
            query=list(query_vector),
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        return [self._search_result(point.payload or {}, point.score) for point in response.points]

    def delete_document(self, document_id: str) -> None:
        """Remove every vector associated with a document identifier."""
        if not self._client.collection_exists(self._collection_name):
            return
        self._client.delete(
            collection_name=self._collection_name,
            points_selector=models.FilterSelector(filter=self._document_filter(document_id)),
            wait=True,
        )

    def close(self) -> None:
        """Release underlying client resources."""
        self._client.close()

    def _validate_vectors(
        self,
        chunks: Sequence[DocumentChunk],
        vectors: Sequence[Sequence[float]],
    ) -> None:
        if len(chunks) != len(vectors):
            raise VectorStoreError("Each chunk must have exactly one embedding vector.")
        if any(len(vector) != self._vector_dimension for vector in vectors):
            raise VectorStoreError("An embedding vector has an unexpected dimension.")

    @staticmethod
    def _point_id(chunk_id: str) -> str:
        return str(uuid5(NAMESPACE_URL, f"document-intelligence:{chunk_id}"))

    @staticmethod
    def _payload(chunk: DocumentChunk) -> dict[str, Any]:
        return {
            "chunk_id": chunk.chunk_id,
            "document_id": chunk.document_id,
            "chunk_index": chunk.chunk_index,
            "filename": chunk.filename,
            "section_headings": chunk.section_headings,
            "page_references": chunk.page_references,
            "original_text": chunk.original_text,
            "contextualized_text": chunk.contextualized_text,
            "section_id": chunk.section_id,
            "parent_section_id": chunk.parent_section_id,
            "section_title": chunk.section_title,
            "section_level": chunk.section_level,
            "heading_path": chunk.heading_path,
            "section_chunk_index": chunk.section_chunk_index,
            "section_type": chunk.section_type.value,
            "is_searchable": chunk.is_searchable,
        }

    @staticmethod
    def _document_filter(document_id: str) -> models.Filter:
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=document_id),
                )
            ]
        )

    @classmethod
    def _search_filter(cls, document_id: str | None, include_non_searchable: bool) -> models.Filter | None:
        if include_non_searchable:
            return cls._document_filter(document_id) if document_id else None

        conditions: list[models.FieldCondition | models.IsEmptyCondition] = [
            models.FieldCondition(key="is_searchable", match=models.MatchValue(value=True)),
            models.IsEmptyCondition(is_empty=models.PayloadField(key="is_searchable")),
        ]
        must = cls._document_filter(document_id).must if document_id else None
        return models.Filter(
            must=must,
            min_should=models.MinShould(conditions=conditions, min_count=1),
        )

    @staticmethod
    def _search_result(payload: dict[str, Any], score: float) -> SearchResult:
        return SearchResult(
            chunk_id=str(payload["chunk_id"]),
            document_id=str(payload["document_id"]),
            filename=str(payload["filename"]),
            section_headings=list(payload["section_headings"]),
            page_references=list(payload["page_references"]),
            original_text=str(payload["original_text"]),
            contextualized_text=str(payload["contextualized_text"]),
            score=score,
            section_id=payload.get("section_id"),
            parent_section_id=payload.get("parent_section_id"),
            section_title=payload.get("section_title"),
            section_level=payload.get("section_level"),
            heading_path=list(payload["heading_path"]) if payload.get("heading_path") is not None else None,
            section_chunk_index=payload.get("section_chunk_index"),
            section_type=SectionType(payload.get("section_type", SectionType.CONTENT.value)),
            is_searchable=bool(payload.get("is_searchable", True)),
        )
