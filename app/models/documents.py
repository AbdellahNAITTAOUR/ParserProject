from typing import Any

from pydantic import BaseModel, Field

from app.models.hierarchy import DocumentSection, SectionType


class ParseDocumentResponse(BaseModel):
    """Structured parsing output for an uploaded document."""

    document_id: str = Field(description="Generated or caller-supplied document identifier.")
    filename: str = Field(description="Original uploaded filename.")
    markdown: str = Field(description="Docling Markdown export of the document.")
    document: dict[str, Any] = Field(
        description="Native Docling document export, including available structure and provenance."
    )


class DocumentChunkResponse(BaseModel):
    """A chunk and its preserved document context."""

    document_id: str
    chunk_id: str
    chunk_index: int
    filename: str
    section_headings: list[str]
    page_references: list[int]
    original_text: str
    contextualized_text: str
    token_count: int
    section_id: str | None = None
    parent_section_id: str | None = None
    section_title: str | None = None
    section_level: int | None = None
    heading_path: list[str] = Field(default_factory=list)
    section_chunk_index: int | None = None
    section_type: SectionType = SectionType.CONTENT
    is_searchable: bool = True


class ChunkDocumentResponse(BaseModel):
    """Inspectable chunking result for a document upload."""

    document_id: str
    filename: str
    strategy: str
    chunks: list[DocumentChunkResponse]


class IndexDocumentResponse(BaseModel):
    """Indexing result for a document upload."""

    document_id: str
    filename: str
    chunk_count: int


class SearchResultResponse(BaseModel):
    """A semantically matched document chunk and its source context."""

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


class SearchDocumentsResponse(BaseModel):
    """Semantic search results for a natural-language query."""

    query: str
    results: list[SearchResultResponse]


class HierarchyDocumentResponse(BaseModel):
    """Inspectable hierarchy reconstructed from an uploaded document."""

    document_id: str
    filename: str
    title: str | None
    sections: list[DocumentSection]
    section_count: int
    source_metadata: dict[str, object]
    warnings: list[str]
