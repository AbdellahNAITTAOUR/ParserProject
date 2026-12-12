import hashlib
from typing import Any

from app.models.hierarchy import DocumentHierarchy, DocumentSection, SectionContent
from app.services.document_chunker import DocumentChunk, DocumentChunkingError
from app.services.embedding_token_budget import EmbeddingTokenBudget


class SectionAwareChunker:
    """Create tokenizer-bounded chunks without combining separate document sections."""

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer
        self._embedding_token_budget = EmbeddingTokenBudget(tokenizer, tokenizer.get_max_tokens())

    def chunk(self, hierarchy: DocumentHierarchy) -> list[DocumentChunk]:
        """Chunk each section's direct content before continuing to its children."""
        chunks: list[DocumentChunk] = []
        for section in hierarchy.sections:
            self._chunk_section(section, hierarchy.filename, chunks)
        return chunks

    def _chunk_section(
        self,
        section: DocumentSection,
        filename: str,
        chunks: list[DocumentChunk],
    ) -> None:
        section_chunk_index = 0
        content_buffer: list[SectionContent] = []
        for content in section.content:
            for part in self._split_content(content, section.heading_path):
                candidate = [*content_buffer, part]
                if content_buffer and not self._embedding_token_budget.fits_passage(
                    self._contextualize(section.heading_path, candidate)
                ):
                    chunks.append(self._create_chunk(section, filename, chunks, section_chunk_index, content_buffer))
                    section_chunk_index += 1
                    content_buffer = [part]
                else:
                    content_buffer = candidate

        if content_buffer:
            chunks.append(self._create_chunk(section, filename, chunks, section_chunk_index, content_buffer))
        for child in section.children:
            self._chunk_section(child, filename, chunks)

    def _split_content(self, content: SectionContent, heading_path: list[str]) -> list[SectionContent]:
        contextualized = self._contextualize(heading_path, [content])
        if self._embedding_token_budget.fits_passage(contextualized):
            return [content]

        context_tokens = self._embedding_token_budget.count_passage_tokens(self._contextualize(heading_path, []))
        available_tokens = self._max_tokens - context_tokens
        if available_tokens <= 0:
            raise DocumentChunkingError("The section heading path exceeds the configured token limit.")

        while available_tokens > 0:
            split_content = [
                SectionContent(
                    content_type=content.content_type,
                    text=part,
                    page_references=content.page_references,
                )
                for part in self._split_text(content.text, available_tokens)
            ]
            if all(
                self._embedding_token_budget.fits_passage(self._contextualize(heading_path, [part]))
                for part in split_content
            ):
                return split_content
            available_tokens -= 1
        raise DocumentChunkingError("A section content element cannot fit within the configured token limit.")

    def _split_text(self, text: str, max_tokens: int) -> list[str]:
        tokenizer_factory = getattr(self._tokenizer, "get_tokenizer", None)
        if callable(tokenizer_factory):
            tokenizer = tokenizer_factory()
            try:
                encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
                offsets = encoded["offset_mapping"]
                if offsets:
                    parts: list[str] = []
                    character_start = 0
                    for start in range(0, len(offsets), max_tokens):
                        character_end = offsets[min(start + max_tokens, len(offsets)) - 1][1]
                        parts.append(text[character_start:character_end])
                        character_start = character_end
                    if character_start < len(text):
                        parts[-1] += text[character_start:]
                    return parts
            except (KeyError, TypeError, ValueError):
                pass

        words = text.split()
        return [" ".join(words[index : index + max_tokens]) for index in range(0, len(words), max_tokens)]

    def _create_chunk(
        self,
        section: DocumentSection,
        filename: str,
        chunks: list[DocumentChunk],
        section_chunk_index: int,
        content: list[SectionContent],
    ) -> DocumentChunk:
        original_text = "\n\n".join(item.text for item in content)
        contextualized_text = self._contextualize(section.heading_path, content)
        token_count = self._token_count(contextualized_text)
        if not self._embedding_token_budget.fits_passage(contextualized_text):
            raise DocumentChunkingError("A complete section embedding passage exceeds the configured token limit.")
        return DocumentChunk(
            document_id=section.document_id,
            chunk_id=self._chunk_id(section.section_id, section_chunk_index, original_text),
            chunk_index=len(chunks),
            filename=filename,
            section_headings=section.heading_path,
            page_references=sorted({page for item in content for page in item.page_references}),
            original_text=original_text,
            contextualized_text=contextualized_text,
            token_count=token_count,
            section_id=section.section_id,
            parent_section_id=section.parent_id,
            section_title=section.title,
            section_level=section.level,
            heading_path=section.heading_path,
            section_chunk_index=section_chunk_index,
            section_type=section.section_type,
            is_searchable=section.is_searchable,
        )

    @staticmethod
    def _contextualize(heading_path: list[str], content: list[SectionContent]) -> str:
        heading_context = "\n> ".join(heading_path)
        original_text = "\n\n".join(item.text for item in content)
        return f"{heading_context}\n\n{original_text}" if heading_context else original_text

    @staticmethod
    def _chunk_id(section_id: str, section_chunk_index: int, original_text: str) -> str:
        identifier = f"{section_id}:{section_chunk_index}:{original_text}"
        return hashlib.sha256(identifier.encode("utf-8")).hexdigest()

    @property
    def _max_tokens(self) -> int:
        return self._tokenizer.get_max_tokens()

    def _token_count(self, text: str) -> int:
        return self._tokenizer.count_tokens(text)
