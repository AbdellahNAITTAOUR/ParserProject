import re
from collections.abc import Callable
from typing import Any

from app.models.hierarchy import (
    DocumentHierarchy,
    DocumentSection,
    SectionContent,
    SectionMetadata,
    section_id_for,
)
from app.services.document_processor import ProcessedDocument
from app.services.section_classifier import SectionClassifier


class DocumentHierarchyError(Exception):
    """Raised when a processed document cannot be converted into a section tree."""


NUMBERED_HEADING_PATTERN = re.compile(r"^\s*\d+(?:\.\d+)*\.?\s+\S")


class DocumentHierarchyBuilder:
    """Reconstruct a section tree from ordered native Docling document items."""

    def __init__(
        self,
        token_counter: Callable[[str], int] | None = None,
        section_classifier: SectionClassifier | None = None,
    ) -> None:
        self._token_counter = token_counter or (lambda text: len(text.split()))
        self._section_classifier = section_classifier or SectionClassifier()

    def build(self, processed_document: ProcessedDocument) -> DocumentHierarchy:
        """Build a hierarchy without embedding or storing document content."""
        document = processed_document.docling_document
        if document is None or not hasattr(document, "iterate_items"):
            raise DocumentHierarchyError("The native Docling document is required for hierarchy extraction.")

        hierarchy = DocumentHierarchy(
            document_id=processed_document.metadata.document_id,
            filename=processed_document.metadata.filename,
            source_metadata=processed_document.metadata.source_metadata,
        )
        active_sections: list[DocumentSection] = []
        synthetic_root: DocumentSection | None = None
        section_index = 0
        found_heading = False

        for item, _ in document.iterate_items():
            label = self._label(item)
            text = self._item_text(item, document)
            if label == "title":
                if text and hierarchy.title is None:
                    hierarchy.title = text
                continue

            heading_level = self._heading_level(item, label, text)
            if heading_level is not None:
                found_heading = True
                while active_sections and active_sections[-1].level >= heading_level:
                    active_sections.pop()

                parent = active_sections[-1] if active_sections else None
                if parent is None and active_sections:
                    hierarchy.warnings.append(f"Heading '{text}' has no valid parent section.")
                heading_path = [*parent.heading_path, text] if parent else [text]
                section = self._new_section(
                    processed_document,
                    section_index,
                    parent,
                    text,
                    heading_level,
                    heading_path,
                    self._page_references(item),
                )
                section_index += 1
                if parent is None:
                    hierarchy.sections.append(section)
                else:
                    parent.children.append(section)
                active_sections.append(section)
                continue

            if not self._is_content(label, text):
                continue

            if active_sections:
                section = active_sections[-1]
            else:
                if synthetic_root is None:
                    synthetic_root = self._new_section(
                        processed_document,
                        section_index,
                        None,
                        hierarchy.title or "Document",
                        0,
                        [hierarchy.title or "Document"],
                        [],
                    )
                    section_index += 1
                    hierarchy.sections.append(synthetic_root)
                section = synthetic_root
            section.content.append(
                SectionContent(
                    content_type=label,
                    text=text,
                    page_references=self._page_references(item),
                )
            )

        if not found_heading:
            hierarchy.warnings.append("No reliable section headings were found; content is in a synthetic root section.")
        self._finalize_metadata(hierarchy.sections)
        return hierarchy

    @staticmethod
    def _label(item: Any) -> str:
        label = getattr(item, "label", "")
        return str(getattr(label, "value", label))

    @staticmethod
    def _item_text(item: Any, document: Any) -> str:
        text = getattr(item, "text", None)
        if isinstance(text, str) and text.strip():
            return text.strip()
        export_to_markdown = getattr(item, "export_to_markdown", None)
        if callable(export_to_markdown):
            try:
                return str(export_to_markdown(document)).strip()
            except Exception:
                return ""
        return ""

    @staticmethod
    def _heading_level(item: Any, label: str, text: str) -> int | None:
        if label != "section_header" or not text:
            return None
        level = getattr(item, "level", None)
        if isinstance(level, int) and level >= 1:
            return level
        if NUMBERED_HEADING_PATTERN.match(text):
            number = text.strip().split(maxsplit=1)[0].rstrip(".")
            return number.count(".") + 1
        return 1

    @staticmethod
    def _is_content(label: str, text: str) -> bool:
        return label not in {"", "title", "section_header"} and bool(text)

    @staticmethod
    def _page_references(item: Any) -> list[int]:
        return sorted(
            {
                provenance.page_no
                for provenance in getattr(item, "prov", [])
                if getattr(provenance, "page_no", None) is not None
            }
        )

    def _new_section(
        self,
        processed_document: ProcessedDocument,
        section_index: int,
        parent: DocumentSection | None,
        title: str,
        level: int,
        heading_path: list[str],
        page_references: list[int],
    ) -> DocumentSection:
        section_id = section_id_for(processed_document.metadata.document_id, section_index, heading_path)
        section_type, is_searchable = self._section_classifier.classify(
            title,
            parent.section_type if parent else None,
        )
        return DocumentSection(
            section_id=section_id,
            document_id=processed_document.metadata.document_id,
            parent_id=parent.section_id if parent else None,
            title=title,
            level=level,
            heading_path=heading_path,
            metadata=SectionMetadata(
                page_references=page_references,
                token_count=0,
                section_index=section_index,
            ),
            section_type=section_type,
            is_searchable=is_searchable,
        )

    def _finalize_metadata(self, sections: list[DocumentSection]) -> None:
        for section in sections:
            section.metadata.page_references = sorted(
                {
                    *section.metadata.page_references,
                    *(page_no for content in section.content for page_no in content.page_references),
                }
            )
            section.metadata.token_count = self._token_counter("\n\n".join(content.text for content in section.content))
            self._finalize_metadata(section.children)
