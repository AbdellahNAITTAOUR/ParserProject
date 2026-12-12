from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.services.document_parser import DocumentParser, DocumentParsingError


def test_parser_returns_markdown_and_native_document_export(tmp_path: Path) -> None:
    source_path = tmp_path / "manual.pdf"
    source_path.write_bytes(b"PDF")
    document = Mock()
    document.export_to_markdown.return_value = "# Manual"
    document.export_to_dict.return_value = {"body": {"children": []}, "pages": {"1": {}}}
    converter = Mock()
    converter.convert.return_value = SimpleNamespace(document=document)

    parsed_document = DocumentParser(converter=converter).parse(source_path)

    assert parsed_document.markdown == "# Manual"
    assert parsed_document.document["pages"] == {"1": {}}
    converter.convert.assert_called_once_with(source_path)


def test_parser_raises_domain_error_for_converter_failure(tmp_path: Path) -> None:
    source_path = tmp_path / "invalid.pdf"
    source_path.write_bytes(b"not a PDF")
    converter = Mock()
    converter.convert.side_effect = RuntimeError("invalid source")

    with pytest.raises(DocumentParsingError, match="could not be parsed"):
        DocumentParser(converter=converter).parse(source_path)
