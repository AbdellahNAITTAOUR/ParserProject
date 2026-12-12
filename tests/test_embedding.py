from dataclasses import dataclass
from math import sqrt

import pytest

from app.services.document_chunker import DocumentChunk
from app.services.embedding import EmbeddingError, EmbeddingService, get_embedding_service


@dataclass
class FakeEmbeddingModel:
    dimension: int = 3

    def __post_init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def get_embedding_dimension(self) -> int:
        return self.dimension

    def encode(self, inputs: list[str], **kwargs: object) -> list[list[float]]:
        self.calls.append({"inputs": inputs, **kwargs})
        return [[0.0, 0.6, 0.8] for _ in inputs]


def _chunk() -> DocumentChunk:
    return DocumentChunk(
        document_id="document-1",
        chunk_id="chunk-1",
        chunk_index=0,
        filename="manual.pdf",
        section_headings=[],
        page_references=[],
        original_text="Torque specifications",
        contextualized_text="Installation\nTighten bolts to 20 Nm.",
        token_count=8,
    )


def test_embedding_service_applies_e5_prefixes_and_batches() -> None:
    model = FakeEmbeddingModel()
    service = EmbeddingService("unused", batch_size=12, model=model)

    document_vectors = service.embed_document_chunks([_chunk()])
    query_vector = service.embed_query("What is the bolt torque?")

    assert document_vectors == [[0.0, 0.6, 0.8]]
    assert query_vector == [0.0, 0.6, 0.8]
    assert model.calls == [
        {
            "inputs": ["passage: Installation\nTighten bolts to 20 Nm."],
            "batch_size": 12,
            "convert_to_numpy": True,
            "normalize_embeddings": True,
            "show_progress_bar": False,
        },
        {
            "inputs": ["query: What is the bolt torque?"],
            "batch_size": 12,
            "convert_to_numpy": True,
            "normalize_embeddings": True,
            "show_progress_bar": False,
        },
    ]


def test_embedding_service_returns_empty_batch_without_model_call() -> None:
    model = FakeEmbeddingModel()

    assert EmbeddingService("unused", model=model).embed_passages([]) == []
    assert model.calls == []


def test_embedding_service_rejects_invalid_vector_dimension() -> None:
    model = FakeEmbeddingModel(dimension=2)

    with pytest.raises(EmbeddingError, match="unexpected dimension"):
        EmbeddingService("unused", model=model).embed_passages(["content"])


def test_embedding_service_factory_caches_model_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    created_models: list[str] = []

    def create_model(model_name: str) -> FakeEmbeddingModel:
        created_models.append(model_name)
        return FakeEmbeddingModel()

    monkeypatch.setattr("app.services.embedding.SentenceTransformer", create_model)
    get_embedding_service.cache_clear()

    first_service = get_embedding_service("intfloat/multilingual-e5-small", 32)
    second_service = get_embedding_service("intfloat/multilingual-e5-small", 32)

    assert first_service is second_service
    assert created_models == ["intfloat/multilingual-e5-small"]
    get_embedding_service.cache_clear()


def test_multilingual_e5_small_generates_normalized_semantic_embeddings() -> None:
    service = EmbeddingService("intfloat/multilingual-e5-small", batch_size=2)
    passages = [
        "Install the hydraulic pump on a level concrete foundation.",
        "Quarterly subscription revenue increased by twelve percent.",
    ]

    passage_vectors = service.embed_passages(passages)
    query_vector = service.embed_query("How should the hydraulic pump be mounted?")

    assert service.dimension == 384
    assert len(passage_vectors) == 2
    assert all(len(vector) == service.dimension for vector in passage_vectors)
    assert sqrt(sum(value * value for value in query_vector)) == pytest.approx(1.0, abs=1e-5)

    related_score = sum(query * passage for query, passage in zip(query_vector, passage_vectors[0]))
    unrelated_score = sum(query * passage for query, passage in zip(query_vector, passage_vectors[1]))
    assert related_score > unrelated_score
