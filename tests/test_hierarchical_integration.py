from pathlib import Path

from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from docx import Document
from transformers import AutoTokenizer

from app.services.document_hierarchy import DocumentHierarchyBuilder
from app.services.document_parser import DocumentParser
from app.services.document_processor import DocumentProcessor
from app.services.section_aware_chunker import SectionAwareChunker


def test_real_docx_hierarchy_and_section_chunks_preserve_structure(tmp_path: Path) -> None:
    source_path = tmp_path / "technical-manual.docx"
    document = Document()
    document.add_heading("Technical Installation Manual", level=0)
    document.add_heading("1. Requirements", level=1)
    document.add_paragraph("All components must comply with the specification.")
    document.add_heading("1.1 Materials", level=2)
    document.add_paragraph("Steel components must be corrosion resistant.")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Component"
    table.cell(0, 1).text = "Torque"
    table.cell(1, 0).text = "Mounting bolt"
    table.cell(1, 1).text = "80 Nm"
    document.add_heading("1.1.1 Steel Components", level=3)
    document.add_paragraph(" ".join(["Inspect steel components before assembly."] * 18))
    document.save(source_path)

    processed_document = DocumentProcessor().process(
        DocumentParser().parse(source_path),
        filename=source_path.name,
        external_document_id="technical-manual",
    )
    hierarchy = DocumentHierarchyBuilder().build(processed_document)
    tokenizer = HuggingFaceTokenizer(
        tokenizer=AutoTokenizer.from_pretrained("intfloat/multilingual-e5-small"),
        max_tokens=48,
    )
    chunks = SectionAwareChunker(tokenizer).chunk(hierarchy)
    special_tokens = tokenizer.get_tokenizer().num_special_tokens_to_add(pair=False)

    requirements = hierarchy.sections[0]
    materials = requirements.children[0]
    steel_components = materials.children[0]
    assert hierarchy.title == "Technical Installation Manual"
    assert steel_components.heading_path == ["1. Requirements", "1.1 Materials", "1.1.1 Steel Components"]
    assert [content.text for content in requirements.content] == ["All components must comply with the specification."]
    assert any("Mounting bolt" in content.text for content in materials.content)
    assert all(chunk.section_id for chunk in chunks)
    assert all(
        tokenizer.count_tokens(f"passage: {chunk.contextualized_text}") + special_tokens <= 48
        for chunk in chunks
    )
    steel_text = steel_components.content[0].text
    assert "".join(chunk.original_text for chunk in chunks if chunk.section_id == steel_components.section_id) == steel_text


def test_real_pdf_without_reliable_structure_remains_chunking_compatible(tmp_path: Path) -> None:
    source_path = tmp_path / "manual.pdf"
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
    content.extend(b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n" + str(xref_offset).encode() + b"\n%%EOF\n")
    source_path.write_bytes(content)

    processed_document = DocumentProcessor().process(
        DocumentParser().parse(source_path),
        filename=source_path.name,
        external_document_id="pdf-manual",
    )
    hierarchy = DocumentHierarchyBuilder().build(processed_document)

    assert hierarchy.sections
    assert all(section.document_id == "pdf-manual" for section in hierarchy.sections)
