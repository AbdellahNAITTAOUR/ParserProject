from pathlib import Path

from docx import Document

from app.services.document_parser import DocumentParser
from app.services.document_chunker import DocumentChunker
from app.services.document_processor import DocumentProcessor


def _write_minimal_pdf(path: Path) -> None:
    stream = b"BT /F1 18 Tf 72 720 Td (Engineering Manual) Tj ET"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    content = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for index, object_content in enumerate(objects, start=1):
        offsets.append(len(content))
        content.extend(f"{index} 0 obj\n".encode())
        content.extend(object_content)
        content.extend(b"\nendobj\n")

    xref_offset = len(content)
    content.extend(b"xref\n0 6\n0000000000 65535 f \n")
    for offset in offsets[1:]:
        content.extend(f"{offset:010d} 00000 n \n".encode())
    content.extend(
        b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n"
        + str(xref_offset).encode()
        + b"\n%%EOF\n"
    )
    path.write_bytes(content)


def test_docling_parses_pdf_with_text_and_page_structure(tmp_path: Path) -> None:
    source_path = tmp_path / "engineering-manual.pdf"
    _write_minimal_pdf(source_path)

    parsed_document = DocumentParser().parse(source_path)

    assert "Engineering Manual" in parsed_document.markdown
    assert parsed_document.document["pages"]


def test_docling_parses_docx_with_heading_paragraph_and_table(tmp_path: Path) -> None:
    source_path = tmp_path / "engineering-manual.docx"
    document = Document()
    document.add_heading("Installation", level=1)
    document.add_paragraph("Install the equipment on a level surface.")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Component"
    table.cell(0, 1).text = "Torque"
    table.cell(1, 0).text = "Mounting bolt"
    table.cell(1, 1).text = "20 Nm"
    document.save(source_path)

    parsed_document = DocumentParser().parse(source_path)

    assert "Installation" in parsed_document.markdown
    assert "Mounting bolt" in parsed_document.markdown
    assert parsed_document.document["body"]

    processed_document = DocumentProcessor().process(parsed_document, filename=source_path.name)
    chunks = DocumentChunker(
        embedding_model="intfloat/multilingual-e5-small",
        max_tokens=384,
    ).chunk(processed_document)

    assert chunks
    assert all(chunk.token_count <= 384 for chunk in chunks)
    assert any("Installation" in chunk.contextualized_text for chunk in chunks)
