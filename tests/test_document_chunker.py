from dataclasses import dataclass
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from app.services.document_chunker import DocumentChunkingError, DocumentChunker
from app.services.document_processor import DocumentMetadata, ProcessedDocument


@dataclass
class FakeProvenance:
    page_no: int


@dataclass
class FakeDocumentItem:
    prov: list[FakeProvenance]


class FakeTokenizer:
    def __init__(self, max_tokens: int) -> None:
        self._max_tokens = max_tokens

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def get_max_tokens(self) -> int:
        return self._max_tokens


class FakeHybridChunker:
    def __init__(self, chunks: list[SimpleNamespace]) -> None:
        self._chunks = chunks

    def chunk(self, _: object) -> list[SimpleNamespace]:
        return self._chunks

    @staticmethod
    def contextualize(chunk: SimpleNamespace) -> str:
        return f"Installation\n{chunk.text}"


def _processed_document() -> ProcessedDocument:
    return ProcessedDocument(
        metadata=DocumentMetadata(
            document_id="document-abc",
            filename="manual.pdf",
            content_hash="abc",
            processed_at=datetime(2026, 12, 11, tzinfo=UTC),
            source_metadata={},
        ),
        markdown="# Installation",
        document={"body": {}},
        docling_document=object(),
    )


def test_chunker_preserves_chunk_source_metadata_and_generates_stable_ids() -> None:
    metadata = SimpleNamespace(
        headings=["Installation"],
        doc_items=[
            FakeDocumentItem(prov=[FakeProvenance(page_no=2), FakeProvenance(page_no=1)]),
            FakeDocumentItem(prov=[FakeProvenance(page_no=2)]),
        ],
    )
    source_chunk = SimpleNamespace(text="Tighten bolts to 20 Nm.", meta=metadata)
    chunker = DocumentChunker(
        embedding_model="unused",
        max_tokens=10,
        tokenizer=FakeTokenizer(max_tokens=10),
        chunker=FakeHybridChunker([source_chunk]),
    )

    chunks = chunker.chunk(_processed_document())

    assert len(chunks) == 1
    assert chunks[0].document_id == "document-abc"
    assert chunks[0].chunk_index == 0
    assert chunks[0].filename == "manual.pdf"
    assert chunks[0].section_headings == ["Installation"]
    assert chunks[0].page_references == [1, 2]
    assert chunks[0].original_text == "Tighten bolts to 20 Nm."
    assert chunks[0].contextualized_text == "Installation\nTighten bolts to 20 Nm."
    assert chunks[0].token_count == 6
    assert chunks[0].chunk_id == chunker.chunk(_processed_document())[0].chunk_id


def test_chunker_marks_flat_chunks_under_contents_heading_as_non_searchable() -> None:
    metadata = SimpleNamespace(headings=["Contents", "Chapter 1"], doc_items=[])
    source_chunk = SimpleNamespace(text="1. Requirements 4", meta=metadata)
    chunker = DocumentChunker(
        embedding_model="unused",
        max_tokens=10,
        tokenizer=FakeTokenizer(max_tokens=10),
        chunker=FakeHybridChunker([source_chunk]),
    )

    chunk = chunker.chunk(_processed_document())[0]

    assert chunk.section_type.value == "table_of_contents"
    assert not chunk.is_searchable


def test_chunker_rejects_contextualized_text_over_token_limit() -> None:
    source_chunk = SimpleNamespace(text="one two three", meta=SimpleNamespace(headings=[], doc_items=[]))
    chunker = DocumentChunker(
        embedding_model="unused",
        max_tokens=3,
        tokenizer=FakeTokenizer(max_tokens=3),
        chunker=FakeHybridChunker([source_chunk]),
    )

    with pytest.raises(DocumentChunkingError, match="exceeds the configured token limit"):
        chunker.chunk(_processed_document())


def test_chunker_requires_native_docling_document() -> None:
    processed_document = _processed_document()
    object.__setattr__(processed_document, "docling_document", None)
    chunker = DocumentChunker(
        embedding_model="unused",
        max_tokens=3,
        tokenizer=FakeTokenizer(max_tokens=3),
        chunker=FakeHybridChunker([]),
    )

    with pytest.raises(DocumentChunkingError, match="native Docling document"):
        chunker.chunk(processed_document)
