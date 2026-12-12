import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from docling.document_converter import DocumentConverter

logger = logging.getLogger(__name__)


class DocumentParsingError(Exception):
    """Raised when Docling cannot produce a structured document."""


@dataclass(frozen=True)
class ParsedDocument:
    """Native Docling exports retained for subsequent processing phases."""

    markdown: str
    document: dict[str, Any]
    docling_document: Any | None = None


class DocumentParser:
    """Parse supported files with a process-wide Docling converter."""

    def __init__(self, converter: DocumentConverter | None = None) -> None:
        self._converter = converter or DocumentConverter()

    def parse(self, source_path: Path) -> ParsedDocument:
        """Convert a PDF or DOCX file while preserving the Docling document structure."""
        try:
            result = self._converter.convert(source_path)
            document = result.document
            if document is None:
                raise DocumentParsingError("The document could not be parsed.")

            return ParsedDocument(
                markdown=document.export_to_markdown(),
                document=document.export_to_dict(),
                docling_document=document,
            )
        except DocumentParsingError:
            raise
        except Exception as error:
            logger.exception("Document parsing failed for filename=%s", source_path.name)
            raise DocumentParsingError("The document could not be parsed.") from error
