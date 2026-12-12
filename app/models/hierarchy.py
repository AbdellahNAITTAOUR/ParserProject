import hashlib
import json
from enum import Enum

from pydantic import BaseModel, Field


class SectionType(str, Enum):
    """Classification values available for document sections."""

    CONTENT = "content"
    TABLE_OF_CONTENTS = "table_of_contents"


def section_id_for(document_id: str, section_index: int, heading_path: list[str]) -> str:
    """Create a stable identifier from a section's document-relative structure."""
    structural_key = json.dumps(
        {
            "document_id": document_id,
            "section_index": section_index,
            "heading_path": heading_path,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return f"section-{hashlib.sha256(structural_key.encode('utf-8')).hexdigest()}"


class SectionContent(BaseModel):
    """One direct, ordered content element belonging to a document section."""

    content_type: str = Field(description="Docling element type, such as text, list_item, or table.")
    text: str = Field(description="Textual representation of the source element.")
    page_references: list[int] = Field(default_factory=list, description="Available source page numbers.")


class SectionMetadata(BaseModel):
    """Source and positional details for one section."""

    page_references: list[int] = Field(default_factory=list)
    token_count: int = Field(ge=0)
    section_index: int = Field(ge=0)


class DocumentSection(BaseModel):
    """A heading-scoped node containing only its direct source content."""

    section_id: str
    document_id: str
    parent_id: str | None = None
    title: str
    level: int = Field(ge=0)
    heading_path: list[str] = Field(default_factory=list)
    content: list[SectionContent] = Field(default_factory=list)
    children: list["DocumentSection"] = Field(default_factory=list)
    metadata: SectionMetadata
    section_type: SectionType = SectionType.CONTENT
    is_searchable: bool = True


class DocumentHierarchy(BaseModel):
    """The reconstructed heading tree and document-level hierarchy information."""

    document_id: str
    filename: str
    title: str | None = None
    sections: list[DocumentSection] = Field(default_factory=list)
    source_metadata: dict[str, object] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


DocumentSection.model_rebuild()
