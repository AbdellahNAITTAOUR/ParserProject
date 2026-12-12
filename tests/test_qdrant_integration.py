from uuid import uuid4

import pytest
from qdrant_client import QdrantClient

from app.models.hierarchy import SectionType
from app.services.document_chunker import DocumentChunk
from app.services.vector_store import VectorStore


def _chunk(
    chunk_id: str,
    document_id: str,
    text: str,
    section_type: SectionType = SectionType.CONTENT,
    is_searchable: bool = True,
) -> DocumentChunk:
    return DocumentChunk(
        document_id=document_id,
        chunk_id=chunk_id,
        chunk_index=0,
        filename="manual.pdf",
        section_headings=["Installation"],
        page_references=[1],
        original_text=text,
        contextualized_text=f"Installation\n{text}",
        token_count=4,
        section_type=section_type,
        is_searchable=is_searchable,
    )


@pytest.mark.integration
def test_qdrant_vector_store_reindexes_and_filters_running_service() -> None:
    client = QdrantClient(url="http://127.0.0.1:6333")
    collection_name = f"integration_chunks_{uuid4().hex}"
    try:
        try:
            client.get_collections()
        except Exception as error:
            pytest.skip(f"Qdrant is unavailable: {error}")

        store = VectorStore(
            collection_name=collection_name,
            vector_dimension=3,
            client=client,
        )
        first_chunk = _chunk("first", "document-one", "First installation instruction")
        replacement_chunk = _chunk("replacement", "document-one", "Replacement installation instruction")
        other_chunk = _chunk("other", "document-two", "Unrelated revenue instruction")

        store.replace_document([first_chunk], [[1.0, 0.0, 0.0]])
        store.replace_document([other_chunk], [[0.0, 1.0, 0.0]])
        store.replace_document([replacement_chunk], [[1.0, 0.0, 0.0]])

        results = store.search([1.0, 0.0, 0.0], limit=5, document_id="document-one")
        assert [result.chunk_id for result in results] == ["replacement"]
        assert store.search([1.0, 0.0, 0.0], limit=5, document_id="missing") == []
    finally:
        if client.collection_exists(collection_name):
            client.delete_collection(collection_name)
        client.close()


@pytest.mark.integration
def test_qdrant_filters_table_of_contents_chunks_running_service() -> None:
    client = QdrantClient(url="http://127.0.0.1:6333")
    collection_name = f"integration_toc_{uuid4().hex}"
    try:
        try:
            client.get_collections()
        except Exception as error:
            pytest.skip(f"Qdrant is unavailable: {error}")

        store = VectorStore(collection_name=collection_name, vector_dimension=3, client=client)
        technical_chunk = _chunk("technical", "document-one", "Minimum footing width")
        contents_chunk = _chunk(
            "contents",
            "document-one",
            "Contents minimum footing width",
            section_type=SectionType.TABLE_OF_CONTENTS,
            is_searchable=False,
        )
        store.upsert_chunks([technical_chunk, contents_chunk], [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])

        default_results = store.search([1.0, 0.0, 0.0], limit=5, document_id="document-one")
        included_results = store.search(
            [1.0, 0.0, 0.0],
            limit=5,
            document_id="document-one",
            include_non_searchable=True,
        )

        assert [result.chunk_id for result in default_results] == ["technical"]
        assert {result.chunk_id for result in included_results} == {"technical", "contents"}
    finally:
        if client.collection_exists(collection_name):
            client.delete_collection(collection_name)
        client.close()
