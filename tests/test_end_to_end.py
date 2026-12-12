from pathlib import Path
from uuid import uuid4

import pytest
from docx import Document
from qdrant_client import QdrantClient

from app.services.document_chunker import DocumentChunker
from app.services.document_ingestion import DocumentIngestionService
from app.services.document_parser import DocumentParser
from app.services.document_processor import DocumentProcessor
from app.services.document_retrieval import DocumentRetrievalService
from app.services.embedding import get_embedding_service
from app.services.vector_store import VectorStore


@pytest.mark.integration
@pytest.mark.e2e
def test_real_document_ingestion_and_retrieval_pipeline(tmp_path: Path) -> None:
    client = QdrantClient(url="http://127.0.0.1:6333")
    collection_name = f"e2e_chunks_{uuid4().hex}"
    source_path = tmp_path / "pump-manual.docx"
    document_id = f"pump-manual-{uuid4().hex}"
    try:
        try:
            client.get_collections()
        except Exception as error:
            pytest.skip(f"Qdrant is unavailable: {error}")

        document = Document()
        document.add_heading("Pump Installation", level=1)
        document.add_paragraph("Install the hydraulic pump on a level concrete foundation.")
        table = document.add_table(rows=2, cols=2)
        table.cell(0, 0).text = "Component"
        table.cell(0, 1).text = "Torque"
        table.cell(1, 0).text = "Mounting bolt"
        table.cell(1, 1).text = "20 Nm"
        document.save(source_path)

        embedding_service = get_embedding_service("intfloat/multilingual-e5-small", 32)
        vector_store = VectorStore(
            collection_name=collection_name,
            vector_dimension=embedding_service.dimension,
            client=client,
        )
        ingestion_service = DocumentIngestionService(
            DocumentProcessor(),
            DocumentChunker(embedding_model="intfloat/multilingual-e5-small", max_tokens=384),
            embedding_service,
            vector_store,
        )
        retrieval_service = DocumentRetrievalService(embedding_service, vector_store)

        result = ingestion_service.ingest(
            DocumentParser().parse(source_path),
            filename=source_path.name,
            external_document_id=document_id,
        )
        results = retrieval_service.search(
            "What torque should the mounting bolt use?",
            limit=3,
            document_id=document_id,
        )

        assert result.document_id == document_id
        assert result.chunk_count > 0
        assert results
        assert all(search_result.document_id == document_id for search_result in results)
        assert any("20 Nm" in search_result.original_text for search_result in results)
    finally:
        if client.collection_exists(collection_name):
            client.delete_collection(collection_name)
        client.close()
