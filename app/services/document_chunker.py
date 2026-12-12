import hashlib
from dataclasses import dataclass, field
from typing import Any

from app.models.hierarchy import SectionType

from docling_core.transforms.chunker import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from transformers import AutoTokenizer

from app.services.document_processor import ProcessedDocument
from app.services.embedding_token_budget import EmbeddingTokenBudget
from app.services.section_classifier import SectionClassifier


class DocumentChunkingError(Exception):
    """Raised when a processed document cannot be chunked safely."""


@dataclass(frozen=True)
class DocumentChunk:
    """A contextualized chunk and the source metadata required for retrieval."""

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
    heading_path: list[str] = field(default_factory=list)
    section_chunk_index: int | None = None
    section_type: SectionType = SectionType.CONTENT
    is_searchable: bool = True


class DocumentChunker:
    """Create tokenizer-bounded, metadata-preserving chunks with Docling HybridChunker."""

    def __init__(
        self,
        embedding_model: str,
        max_tokens: int,
        tokenizer: Any | None = None,
        chunker: Any | None = None,
        section_classifier: SectionClassifier | None = None,
    ) -> None:
        self._embedding_token_limit = max_tokens
        if tokenizer is None:
            model_tokenizer = AutoTokenizer.from_pretrained(embedding_model)
            passage_overhead = len(model_tokenizer.tokenize("passage: ")) + model_tokenizer.num_special_tokens_to_add(
                pair=False
            )
            if max_tokens <= passage_overhead:
                raise DocumentChunkingError("The configured token limit cannot fit an embedding passage prefix.")
            tokenizer = HuggingFaceTokenizer(tokenizer=model_tokenizer, max_tokens=max_tokens - passage_overhead)
        else:
            self._embedding_token_limit = tokenizer.get_max_tokens()
        self._tokenizer = tokenizer
        self._embedding_token_budget = EmbeddingTokenBudget(tokenizer, self._embedding_token_limit)
        self._chunker = chunker or HybridChunker(tokenizer=self._tokenizer)
        self._section_classifier = section_classifier or SectionClassifier()

    def chunk(self, processed_document: ProcessedDocument) -> list[DocumentChunk]:
        """Create contextualized chunks from the preserved native Docling document."""
        if processed_document.docling_document is None:
            raise DocumentChunkingError("The native Docling document is required for chunking.")

        chunks: list[DocumentChunk] = []
        for chunk_index, source_chunk in enumerate(self._chunker.chunk(processed_document.docling_document)):
            contextualized_text = self._chunker.contextualize(source_chunk)
            token_count = self._tokenizer.count_tokens(contextualized_text)
            if not self._embedding_token_budget.fits_passage(contextualized_text):
                raise DocumentChunkingError("A complete embedding passage exceeds the configured token limit.")
            heading_path = list(getattr(source_chunk.meta, "headings", None) or [])
            section_type, is_searchable = self._classify_heading_path(heading_path)

            chunks.append(
                DocumentChunk(
                    document_id=processed_document.metadata.document_id,
                    chunk_id=self._chunk_id(
                        processed_document.metadata.document_id,
                        processed_document.metadata.content_hash,
                        chunk_index,
                        source_chunk.text,
                    ),
                    chunk_index=chunk_index,
                    filename=processed_document.metadata.filename,
                    section_headings=heading_path,
                    page_references=self._page_references(source_chunk.meta),
                    original_text=source_chunk.text,
                    contextualized_text=contextualized_text,
                    token_count=token_count,
                    section_type=section_type,
                    is_searchable=is_searchable,
                )
            )
        return chunks

    @staticmethod
    def _chunk_id(document_id: str, content_hash: str, chunk_index: int, text: str) -> str:
        identifier = f"{document_id}:{content_hash}:{chunk_index}:{text}"
        return hashlib.sha256(identifier.encode("utf-8")).hexdigest()

    @staticmethod
    def _page_references(metadata: Any) -> list[int]:
        page_numbers = {
            provenance.page_no
            for item in getattr(metadata, "doc_items", [])
            for provenance in getattr(item, "prov", [])
            if getattr(provenance, "page_no", None) is not None
        }
        return sorted(page_numbers)

    def _classify_heading_path(self, heading_path: list[str]) -> tuple[SectionType, bool]:
        section_type = SectionType.CONTENT
        is_searchable = True
        for heading in heading_path:
            section_type, is_searchable = self._section_classifier.classify(heading, section_type)
        return section_type, is_searchable
