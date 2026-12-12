from pathlib import Path

import pytest
from qdrant_client import QdrantClient
from qdrant_client import models

from app.models.hierarchy import SectionType
from app.services.document_chunker import DocumentChunk
from app.services.vector_store import VectorStore, VectorStoreError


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
        filename=f"{document_id}.pdf",
        section_headings=["Installation"],
        page_references=[1],
        original_text=text,
        contextualized_text=f"Installation\n{text}",
        token_count=4,
        section_type=section_type,
        is_searchable=is_searchable,
    )


def _store(path: Path) -> VectorStore:
    return VectorStore(
        collection_name="test_chunks",
        vector_dimension=3,
        client=QdrantClient(path=str(path)),
    )


def test_vector_store_searches_filters_replaces_and_deletes_documents(tmp_path: Path) -> None:
    store = _store(tmp_path / "qdrant")
    document_one_old_chunk = _chunk("chunk-one-old", "document-one", "Old installation guidance")
    document_one_new_chunk = _chunk("chunk-one-new", "document-one", "New installation guidance")
    document_two_chunk = _chunk("chunk-two", "document-two", "Revenue guidance")

    store.replace_document([document_one_old_chunk], [[1.0, 0.0, 0.0]])
    store.replace_document([document_two_chunk], [[0.0, 1.0, 0.0]])

    filtered_results = store.search([1.0, 0.0, 0.0], limit=5, document_id="document-one")
    assert [result.chunk_id for result in filtered_results] == ["chunk-one-old"]
    assert filtered_results[0].section_headings == ["Installation"]
    assert filtered_results[0].page_references == [1]

    store.replace_document([document_one_new_chunk], [[1.0, 0.0, 0.0]])
    replaced_results = store.search([1.0, 0.0, 0.0], limit=5, document_id="document-one")
    assert [result.chunk_id for result in replaced_results] == ["chunk-one-new"]

    store.delete_document("document-one")
    assert store.search([1.0, 0.0, 0.0], limit=5, document_id="document-one") == []
    assert [result.chunk_id for result in store.search([0.0, 1.0, 0.0], limit=5)] == ["chunk-two"]
    store.close()


def test_vector_store_uses_deterministic_qdrant_compatible_point_ids() -> None:
    assert VectorStore._point_id("chunk-one") == VectorStore._point_id("chunk-one")
    assert VectorStore._point_id("chunk-one") != VectorStore._point_id("chunk-two")


def test_vector_store_persists_data_across_client_restart(tmp_path: Path) -> None:
    storage_path = tmp_path / "qdrant"
    store = _store(storage_path)
    store.replace_document([_chunk("chunk-one", "document-one", "Pump maintenance")], [[1.0, 0.0, 0.0]])
    store.close()

    restarted_store = _store(storage_path)

    results = restarted_store.search([1.0, 0.0, 0.0], limit=1)
    assert [result.chunk_id for result in results] == ["chunk-one"]
    restarted_store.close()


def test_vector_store_validates_vector_batches(tmp_path: Path) -> None:
    store = _store(tmp_path / "qdrant")
    chunk = _chunk("chunk-one", "document-one", "Pump maintenance")

    with pytest.raises(VectorStoreError, match="exactly one embedding"):
        store.upsert_chunks([chunk], [])
    with pytest.raises(VectorStoreError, match="unexpected dimension"):
        store.upsert_chunks([chunk], [[1.0, 0.0]])
    with pytest.raises(VectorStoreError, match="search limit"):
        store.search([1.0, 0.0, 0.0], limit=0)
    store.close()


def test_vector_store_excludes_non_searchable_chunks_but_keeps_legacy_points(tmp_path: Path) -> None:
    store = _store(tmp_path / "qdrant")
    technical_chunk = _chunk("technical", "document-one", "Minimum footing width")
    contents_chunk = _chunk(
        "contents",
        "document-one",
        "Contents minimum footing width",
        section_type=SectionType.TABLE_OF_CONTENTS,
        is_searchable=False,
    )
    legacy_chunk = _chunk("legacy", "document-one", "Legacy minimum footing width")

    store.upsert_chunks([technical_chunk, contents_chunk], [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    legacy_payload = VectorStore._payload(legacy_chunk)
    legacy_payload.pop("section_type")
    legacy_payload.pop("is_searchable")
    store._client.upsert(
        collection_name="test_chunks",
        points=[
            models.PointStruct(
                id=VectorStore._point_id(legacy_chunk.chunk_id),
                vector=[1.0, 0.0, 0.0],
                payload=legacy_payload,
            )
        ],
        wait=True,
    )

    default_results = store.search([1.0, 0.0, 0.0], limit=5, document_id="document-one")
    included_results = store.search(
        [1.0, 0.0, 0.0],
        limit=5,
        document_id="document-one",
        include_non_searchable=True,
    )

    assert {result.chunk_id for result in default_results} == {"technical", "legacy"}
    assert {result.chunk_id for result in included_results} == {"technical", "contents", "legacy"}
    assert next(result for result in default_results if result.chunk_id == "legacy").is_searchable
    store.close()


def test_vector_store_rejects_existing_collection_with_wrong_dimension(tmp_path: Path) -> None:
    client = QdrantClient(path=str(tmp_path / "qdrant"))
    client.create_collection(
        "test_chunks",
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
    )
    store = VectorStore(collection_name="test_chunks", vector_dimension=3, client=client)

    with pytest.raises(VectorStoreError, match="does not match"):
        store.initialize_collection()
    store.close()
