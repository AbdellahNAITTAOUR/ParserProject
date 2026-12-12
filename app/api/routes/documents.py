import logging
import os
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status

from app.core.config import Settings, get_settings
from app.models.documents import (
    ChunkDocumentResponse,
    DocumentChunkResponse,
    HierarchyDocumentResponse,
    IndexDocumentResponse,
    ParseDocumentResponse,
    SearchDocumentsResponse,
    SearchResultResponse,
)
from app.services.document_chunker import DocumentChunker, DocumentChunkingError
from app.services.document_ingestion import DocumentIngestionError, DocumentIngestionService
from app.services.document_hierarchy import (
    DocumentHierarchyBuilder,
    DocumentHierarchyError,
)
from app.services.document_parser import DocumentParser, DocumentParsingError
from app.services.document_processor import DocumentProcessingError, DocumentProcessor
from app.services.document_retrieval import DocumentRetrievalError, DocumentRetrievalService
from app.services.section_aware_chunker import SectionAwareChunker
from app.services.embedding import EmbeddingService, get_embedding_service
from app.services.vector_store import VectorStore
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])

SUPPORTED_EXTENSIONS = {".pdf", ".docx"}
UPLOAD_CHUNK_SIZE_BYTES = 1_048_576


@lru_cache
def get_document_parser() -> DocumentParser:
    """Provide a parser with one converter per application process."""
    return DocumentParser()


def get_document_processor() -> DocumentProcessor:
    """Provide the stateless processor used after parsing."""
    return DocumentProcessor()


def get_document_hierarchy_builder() -> DocumentHierarchyBuilder:
    """Provide the stateless native-structure hierarchy builder."""
    return DocumentHierarchyBuilder()


@lru_cache
def _create_document_chunker(embedding_model: str, max_tokens: int) -> DocumentChunker:
    return DocumentChunker(embedding_model=embedding_model, max_tokens=max_tokens)


def get_document_chunker(
    settings: Annotated[Settings, Depends(get_settings)],
) -> DocumentChunker:
    """Provide a cached tokenizer-aware chunker for the configured embedding model."""
    return _create_document_chunker(settings.embedding_model, settings.chunk_max_tokens)


@lru_cache
def _create_section_aware_chunker(embedding_model: str, max_tokens: int) -> SectionAwareChunker:
    tokenizer = HuggingFaceTokenizer(
        tokenizer=AutoTokenizer.from_pretrained(embedding_model),
        max_tokens=max_tokens,
    )
    return SectionAwareChunker(tokenizer)


def get_section_aware_chunker(
    settings: Annotated[Settings, Depends(get_settings)],
) -> SectionAwareChunker:
    """Provide a cached tokenizer-aware section chunker for hierarchical strategy requests."""
    return _create_section_aware_chunker(settings.embedding_model, settings.chunk_max_tokens)


@lru_cache
def _create_vector_store(
    url: str,
    api_key: str | None,
    collection_name: str,
    vector_dimension: int,
) -> VectorStore:
    return VectorStore(
        url=url,
        api_key=api_key,
        collection_name=collection_name,
        vector_dimension=vector_dimension,
    )


def get_document_ingestion_service(
    settings: Annotated[Settings, Depends(get_settings)],
    processor: Annotated[DocumentProcessor, Depends(get_document_processor)],
    chunker: Annotated[DocumentChunker, Depends(get_document_chunker)],
    hierarchy_builder: Annotated[DocumentHierarchyBuilder, Depends(get_document_hierarchy_builder)],
    section_aware_chunker: Annotated[SectionAwareChunker, Depends(get_section_aware_chunker)],
) -> DocumentIngestionService:
    """Provide the configured synchronous document ingestion pipeline."""
    embedding_service: EmbeddingService = get_embedding_service(
        settings.embedding_model,
        settings.embedding_batch_size,
    )
    vector_store = _create_vector_store(
        settings.qdrant_url,
        settings.qdrant_api_key,
        settings.qdrant_collection_name,
        embedding_service.dimension,
    )
    return DocumentIngestionService(
        processor,
        chunker,
        embedding_service,
        vector_store,
        hierarchy_builder,
        section_aware_chunker,
    )


def get_document_retrieval_service(
    settings: Annotated[Settings, Depends(get_settings)],
) -> DocumentRetrievalService:
    """Provide the configured semantic document retrieval service."""
    embedding_service: EmbeddingService = get_embedding_service(
        settings.embedding_model,
        settings.embedding_batch_size,
    )
    vector_store = _create_vector_store(
        settings.qdrant_url,
        settings.qdrant_api_key,
        settings.qdrant_collection_name,
        embedding_service.dimension,
    )
    return DocumentRetrievalService(embedding_service, vector_store)


async def _save_upload(file: UploadFile, settings: Settings) -> tuple[str, Path]:
    """Validate and stream an upload to a temporary suffix-preserving file."""
    filename = file.filename or ""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only PDF and DOCX documents are supported.",
        )

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temporary_file:
        temporary_path = Path(temporary_file.name)
        uploaded_size = 0
        while chunk := await file.read(UPLOAD_CHUNK_SIZE_BYTES):
            uploaded_size += len(chunk)
            if uploaded_size > settings.max_upload_size_bytes:
                temporary_file.close()
                os.remove(temporary_path)
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail="The uploaded document exceeds the configured maximum size.",
                )
            temporary_file.write(chunk)
    return filename, temporary_path


async def _cleanup_upload(file: UploadFile, temporary_path: Path | None, filename: str) -> None:
    """Close an upload and remove its temporary source file."""
    await file.close()
    if temporary_path is not None:
        try:
            os.remove(temporary_path)
        except FileNotFoundError:
            pass
        except OSError:
            logger.warning("Failed to remove temporary upload filename=%s", filename)


@router.post("/parse", response_model=ParseDocumentResponse, status_code=status.HTTP_200_OK)
async def parse_document(
    file: Annotated[UploadFile, File(description="A PDF or DOCX document to parse.")],
    parser: Annotated[DocumentParser, Depends(get_document_parser)],
    processor: Annotated[DocumentProcessor, Depends(get_document_processor)],
    settings: Annotated[Settings, Depends(get_settings)],
    external_document_id: Annotated[str | None, Form()] = None,
) -> ParseDocumentResponse:
    """Parse an uploaded document and return native structured Docling exports."""
    filename = file.filename or ""
    temporary_path: Path | None = None
    try:
        filename, temporary_path = await _save_upload(file, settings)
        parsed_document = parser.parse(temporary_path)
        processed_document = processor.process(
            parsed_document,
            filename=filename,
            external_document_id=external_document_id,
        )
        return ParseDocumentResponse(
            document_id=processed_document.metadata.document_id,
            filename=filename,
            markdown=parsed_document.markdown,
            document=parsed_document.document,
        )
    except (DocumentParsingError, DocumentProcessingError) as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(error),
        ) from error
    finally:
        await _cleanup_upload(file, temporary_path, filename)


@router.post("/chunk", response_model=ChunkDocumentResponse, status_code=status.HTTP_200_OK)
async def chunk_document(
    file: Annotated[UploadFile, File(description="A PDF or DOCX document to chunk.")],
    external_document_id: Annotated[str | None, Form()] = None,
    strategy: Annotated[Literal["flat", "hierarchical"], Form()] = "flat",
    parser: DocumentParser = Depends(get_document_parser),
    processor: DocumentProcessor = Depends(get_document_processor),
    chunker: DocumentChunker = Depends(get_document_chunker),
    hierarchy_builder: DocumentHierarchyBuilder = Depends(get_document_hierarchy_builder),
    section_aware_chunker: SectionAwareChunker = Depends(get_section_aware_chunker),
    settings: Settings = Depends(get_settings),
) -> ChunkDocumentResponse:
    """Parse, process, and return inspectable tokenizer-bounded document chunks."""
    filename = file.filename or ""
    temporary_path: Path | None = None
    try:
        filename, temporary_path = await _save_upload(file, settings)
        processed_document = processor.process(
            parser.parse(temporary_path),
            filename=filename,
            external_document_id=external_document_id,
        )
        if strategy == "flat":
            chunks = chunker.chunk(processed_document)
        else:
            chunks = section_aware_chunker.chunk(hierarchy_builder.build(processed_document))
        return ChunkDocumentResponse(
            document_id=processed_document.metadata.document_id,
            filename=filename,
            strategy=strategy,
            chunks=[DocumentChunkResponse(**chunk.__dict__) for chunk in chunks],
        )
    except (DocumentParsingError, DocumentProcessingError, DocumentChunkingError, DocumentHierarchyError) as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(error),
        ) from error
    finally:
        await _cleanup_upload(file, temporary_path, filename)


@router.post("/hierarchy", response_model=HierarchyDocumentResponse, status_code=status.HTTP_200_OK)
async def inspect_document_hierarchy(
    file: Annotated[UploadFile, File(description="A PDF or DOCX document to inspect.")],
    external_document_id: Annotated[str | None, Form()] = None,
    parser: DocumentParser = Depends(get_document_parser),
    processor: DocumentProcessor = Depends(get_document_processor),
    hierarchy_builder: DocumentHierarchyBuilder = Depends(get_document_hierarchy_builder),
    settings: Settings = Depends(get_settings),
) -> HierarchyDocumentResponse:
    """Parse and reconstruct a hierarchy without embedding or persisting content."""
    filename = file.filename or ""
    temporary_path: Path | None = None
    try:
        filename, temporary_path = await _save_upload(file, settings)
        processed_document = processor.process(
            parser.parse(temporary_path),
            filename=filename,
            external_document_id=external_document_id,
        )
        hierarchy = hierarchy_builder.build(processed_document)
        return HierarchyDocumentResponse(
            document_id=hierarchy.document_id,
            filename=hierarchy.filename,
            title=hierarchy.title,
            sections=hierarchy.sections,
            section_count=_section_count(hierarchy.sections),
            source_metadata=hierarchy.source_metadata,
            warnings=hierarchy.warnings,
        )
    except (DocumentParsingError, DocumentProcessingError, DocumentHierarchyError) as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(error),
        ) from error
    finally:
        await _cleanup_upload(file, temporary_path, filename)


@router.post("/index", response_model=IndexDocumentResponse, status_code=status.HTTP_200_OK)
async def index_document(
    file: Annotated[UploadFile, File(description="A PDF or DOCX document to index.")],
    external_document_id: Annotated[str | None, Form()] = None,
    strategy: Annotated[Literal["flat", "hierarchical"], Form()] = "flat",
    parser: DocumentParser = Depends(get_document_parser),
    ingestion_service: DocumentIngestionService = Depends(get_document_ingestion_service),
    settings: Settings = Depends(get_settings),
) -> IndexDocumentResponse:
    """Parse and synchronously index an uploaded document for later retrieval."""
    filename = file.filename or ""
    temporary_path: Path | None = None
    try:
        filename, temporary_path = await _save_upload(file, settings)
        result = ingestion_service.ingest(
            parser.parse(temporary_path),
            filename=filename,
            external_document_id=external_document_id,
            chunking_strategy=strategy,
        )
        return IndexDocumentResponse(**result.__dict__)
    except DocumentParsingError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(error),
        ) from error
    except DocumentIngestionError as error:
        logger.warning("Document indexing failed filename=%s reason=%s", filename, error)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(error),
        ) from error
    finally:
        await _cleanup_upload(file, temporary_path, filename)


@router.get("/search", response_model=SearchDocumentsResponse, status_code=status.HTTP_200_OK)
def search_documents(
    query: str = Query(min_length=1, max_length=1_024, description="Natural-language search query."),
    limit: int = Query(default=5, ge=1, le=100, description="Maximum number of matching chunks."),
    document_id: str | None = Query(default=None, min_length=1, description="Optional document filter."),
    include_non_searchable: bool = Query(
        default=False,
        description="Include table-of-contents and other non-searchable chunks.",
    ),
    retrieval_service: DocumentRetrievalService = Depends(get_document_retrieval_service),
) -> SearchDocumentsResponse:
    """Return the most semantically similar indexed document chunks."""
    try:
        results = retrieval_service.search(
            query,
            limit=limit,
            document_id=document_id,
            include_non_searchable=include_non_searchable,
        )
        return SearchDocumentsResponse(
            query=query,
            results=[SearchResultResponse(**result.__dict__) for result in results],
        )
    except DocumentRetrievalError as error:
        logger.warning("Document search failed document_id=%s reason=%s", document_id, error)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(error),
        ) from error


def _section_count(sections: list[object]) -> int:
    """Count every section node in a hierarchy response tree."""
    return sum(1 + _section_count(section.children) for section in sections)
