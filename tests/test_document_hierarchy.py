from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from app.models.hierarchy import SectionType
from app.services.document_hierarchy import DocumentHierarchyBuilder, DocumentHierarchyError
from app.services.document_processor import DocumentMetadata, ProcessedDocument


def _item(label: str, text: str, level: int | None = None, pages: list[int] | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        label=label,
        text=text,
        level=level,
        prov=[SimpleNamespace(page_no=page_no) for page_no in pages or []],
    )


def _processed_document(items: list[SimpleNamespace]) -> ProcessedDocument:
    return ProcessedDocument(
        metadata=DocumentMetadata(
            document_id="document-42",
            filename="manual.docx",
            content_hash="content-hash",
            processed_at=datetime(2026, 12, 11, tzinfo=UTC),
            source_metadata={"origin": {"filename": "manual.docx"}},
        ),
        markdown="# Manual",
        document={},
        docling_document=SimpleNamespace(iterate_items=lambda: ((item, 0) for item in items)),
    )


def test_builder_reconstructs_nested_sections_without_duplicate_content() -> None:
    processed_document = _processed_document(
        [
            _item("title", "Technical Manual"),
            _item("section_header", "Requirements", level=1, pages=[1]),
            _item("text", "All components must comply.", pages=[1]),
            _item("section_header", "Materials", level=2, pages=[2]),
            _item("text", "Steel must resist corrosion.", pages=[2]),
            _item("section_header", "Installation", level=1, pages=[3]),
            _item("text", "Use qualified personnel.", pages=[3]),
        ]
    )

    hierarchy = DocumentHierarchyBuilder(token_counter=lambda text: len(text.split())).build(processed_document)

    requirements, installation = hierarchy.sections
    materials = requirements.children[0]
    assert hierarchy.title == "Technical Manual"
    assert requirements.heading_path == ["Requirements"]
    assert materials.heading_path == ["Requirements", "Materials"]
    assert materials.parent_id == requirements.section_id
    assert [content.text for content in requirements.content] == ["All components must comply."]
    assert [content.text for content in materials.content] == ["Steel must resist corrosion."]
    assert [content.text for content in installation.content] == ["Use qualified personnel."]
    assert requirements.metadata.page_references == [1]
    assert materials.metadata.page_references == [2]
    assert materials.metadata.token_count == 4


def test_builder_uses_numbering_when_a_native_heading_level_is_missing() -> None:
    processed_document = _processed_document(
        [
            _item("section_header", "2. Requirements", level=None),
            _item("section_header", "2.1 Materials", level=None),
            _item("text", "Use steel."),
        ]
    )

    hierarchy = DocumentHierarchyBuilder().build(processed_document)

    assert hierarchy.sections[0].level == 1
    assert hierarchy.sections[0].children[0].level == 2
    assert hierarchy.sections[0].children[0].heading_path == ["2. Requirements", "2.1 Materials"]


def test_builder_creates_one_synthetic_root_when_no_headings_exist() -> None:
    processed_document = _processed_document(
        [
            _item("title", "Untitled Manual"),
            _item("text", "First paragraph.", pages=[1]),
            _item("table", "| Item | Value |\n| Pump | 20 Nm |", pages=[2]),
        ]
    )

    hierarchy = DocumentHierarchyBuilder().build(processed_document)

    assert len(hierarchy.sections) == 1
    assert hierarchy.sections[0].title == "Untitled Manual"
    assert hierarchy.sections[0].level == 0
    assert [content.content_type for content in hierarchy.sections[0].content] == ["text", "table"]
    assert hierarchy.sections[0].metadata.page_references == [1, 2]
    assert hierarchy.warnings == [
        "No reliable section headings were found; content is in a synthetic root section."
    ]


def test_builder_classifies_table_of_contents_and_descendants_without_removing_them() -> None:
    hierarchy = DocumentHierarchyBuilder().build(
        _processed_document(
            [
                _item("section_header", "Contents.", level=1),
                _item("text", "1. Requirements 4"),
                _item("section_header", "Part One", level=2),
                _item("text", "Requirements 4"),
                _item("section_header", "Table 10 - Minimum width of strip footings", level=1),
                _item("text", "Technical table content."),
            ]
        )
    )

    contents, technical_table = hierarchy.sections
    assert contents.section_type is SectionType.TABLE_OF_CONTENTS
    assert not contents.is_searchable
    assert contents.children[0].section_type is SectionType.TABLE_OF_CONTENTS
    assert not contents.children[0].is_searchable
    assert [content.text for content in contents.content] == ["1. Requirements 4"]
    assert technical_table.section_type is SectionType.CONTENT
    assert technical_table.is_searchable


def test_builder_requires_native_docling_document() -> None:
    processed_document = _processed_document([])
    object.__setattr__(processed_document, "docling_document", None)

    with pytest.raises(DocumentHierarchyError, match="native Docling document"):
        DocumentHierarchyBuilder().build(processed_document)
