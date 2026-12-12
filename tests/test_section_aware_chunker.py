from app.models.hierarchy import DocumentHierarchy, DocumentSection, SectionContent, SectionMetadata, SectionType
from app.services.section_aware_chunker import SectionAwareChunker


class FakeTokenizer:
    def __init__(self, max_tokens: int) -> None:
        self._max_tokens = max_tokens

    @staticmethod
    def count_tokens(text: str) -> int:
        return len(text.split())

    def get_max_tokens(self) -> int:
        return self._max_tokens


def _section(
    section_id: str,
    title: str,
    level: int,
    heading_path: list[str],
    content: list[str],
    children: list[DocumentSection] | None = None,
    parent_id: str | None = None,
) -> DocumentSection:
    return DocumentSection(
        section_id=section_id,
        document_id="document-42",
        parent_id=parent_id,
        title=title,
        level=level,
        heading_path=heading_path,
        content=[SectionContent(content_type="text", text=text, page_references=[1]) for text in content],
        children=children or [],
        metadata=SectionMetadata(section_index=0, token_count=0),
    )


def test_section_aware_chunker_keeps_sections_separate_and_preserves_heading_paths() -> None:
    materials = _section(
        "section-materials",
        "Materials",
        2,
        ["Requirements", "Materials"],
        ["Steel must resist corrosion."],
        parent_id="section-requirements",
    )
    requirements = _section(
        "section-requirements",
        "Requirements",
        1,
        ["Requirements"],
        ["All components must comply."],
        children=[materials],
    )
    hierarchy = DocumentHierarchy(document_id="document-42", filename="manual.docx", sections=[requirements])

    chunks = SectionAwareChunker(FakeTokenizer(max_tokens=20)).chunk(hierarchy)

    assert [chunk.section_id for chunk in chunks] == ["section-requirements", "section-materials"]
    assert chunks[0].original_text == "All components must comply."
    assert chunks[1].original_text == "Steel must resist corrosion."
    assert chunks[1].heading_path == ["Requirements", "Materials"]
    assert chunks[1].contextualized_text == "Requirements\n> Materials\n\nSteel must resist corrosion."
    assert chunks[1].parent_section_id == "section-requirements"


def test_section_aware_chunker_inherits_table_of_contents_classification() -> None:
    contents = _section("section-contents", "Contents", 1, ["Contents"], ["1. Requirements 4"])
    contents.section_type = SectionType.TABLE_OF_CONTENTS
    contents.is_searchable = False

    chunk = SectionAwareChunker(FakeTokenizer(max_tokens=20)).chunk(
        DocumentHierarchy(document_id="document-42", filename="manual.docx", sections=[contents])
    )[0]

    assert chunk.section_type is SectionType.TABLE_OF_CONTENTS
    assert not chunk.is_searchable


def test_section_aware_chunker_splits_large_section_without_discarding_content() -> None:
    section = _section(
        "section-installation",
        "Installation",
        1,
        ["Installation"],
        ["one two three four five six seven eight"],
    )
    hierarchy = DocumentHierarchy(document_id="document-42", filename="manual.docx", sections=[section])

    chunks = SectionAwareChunker(FakeTokenizer(max_tokens=6)).chunk(hierarchy)

    assert [chunk.section_chunk_index for chunk in chunks] == [0, 1]
    assert all(chunk.section_id == "section-installation" for chunk in chunks)
    assert all(chunk.token_count <= 5 for chunk in chunks)
    assert all(len(f"passage: {chunk.contextualized_text}".split()) <= 6 for chunk in chunks)
    assert " ".join(chunk.original_text for chunk in chunks) == "one two three four five six seven eight"


def test_section_aware_chunk_ids_are_stable() -> None:
    hierarchy = DocumentHierarchy(
        document_id="document-42",
        filename="manual.docx",
        sections=[_section("section-installation", "Installation", 1, ["Installation"], ["Install the pump."])],
    )
    chunker = SectionAwareChunker(FakeTokenizer(max_tokens=20))

    assert [chunk.chunk_id for chunk in chunker.chunk(hierarchy)] == [
        chunk.chunk_id for chunk in chunker.chunk(hierarchy)
    ]
