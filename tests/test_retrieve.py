import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from build_index import build_metadata, sha256_file
from embedding_config import EMBEDDING_DIMENSION, MODEL_ID, MODEL_REVISION, QUERY_PREFIX
from retrieve import (
    encode_query,
    format_console_report,
    format_query,
    load_artifacts,
    load_embedding_model,
    retrieve_for_query,
    search_index,
    validate_index_metadata,
    validate_query,
    validate_query_length,
    validate_top_k,
)


class FakeQueryModel:
    def __init__(self, vectors):
        self.vectors = vectors
        self.inputs = None
        self.kwargs = None

    def encode(self, sentences, **kwargs):
        self.inputs = sentences
        self.kwargs = kwargs
        return self.vectors


class FakeSearchIndex:
    def __init__(self, vectors: np.ndarray):
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.ntotal = int(self.vectors.shape[0])
        self.d = int(self.vectors.shape[1])

    def search(self, query_vectors: np.ndarray, top_k: int):
        sims = query_vectors @ self.vectors.T
        order = np.argsort(-sims, axis=1)[:, :top_k]
        top_scores = np.take_along_axis(sims, order, axis=1).astype(np.float32)
        return top_scores, order.astype(np.int64)


class FakeTokenizer:
    def __init__(self, token_ids=None):
        self.token_ids = token_ids or [101, 202, 303]

    def __call__(self, texts, **kwargs):
        assert kwargs.get("truncation") is False
        assert kwargs.get("add_special_tokens") is True
        return {"input_ids": [list(self.token_ids) for _ in texts]}


@pytest.fixture
def sample_chunks():
    return [
        {
            "id": "chunk-1",
            "type": "section",
            "section_number": "1.1",
            "title": "Destination des constructions",
            "content": "Les définitions sont communes à l'ensemble des zones.",
            "metadata": {
                "source": "PLUi de Bordeaux Métropole - Règlement écrit",
                "version": "version 30",
                "zone": "UM 8",
                "pages": [303],
                "section_title": "Destination des constructions",
            },
        },
        {
            "id": "chunk-2",
            "type": "section",
            "section_number": "1.2",
            "title": "Occupations et utilisations du sol interdites",
            "content": "Sont interdites les constructions à destination d'industrie.",
            "metadata": {
                "source": "PLUi de Bordeaux Métropole - Règlement écrit",
                "version": "version 30",
                "zone": "UM 8",
                "pages": [306],
                "section_title": "Occupations et utilisations du sol interdites",
            },
        },
        {
            "id": "chunk-3",
            "type": "section",
            "section_number": "2.2.1",
            "title": "Hauteur maximale des constructions",
            "content": "La hauteur HF et la hauteur HT ne peuvent excéder les seuils fixés.",
            "metadata": {
                "source": "PLUi de Bordeaux Métropole - Règlement écrit",
                "version": "version 30",
                "zone": "UM 8",
                "pages": [327, 328],
                "part": "1/2",
                "section_title": "Hauteur maximale des constructions",
            },
        },
    ]


@pytest.mark.parametrize("bad_query", [None, "", "   ", "\n\t", 123, ["question"]])
def test_validate_query_rejects_empty_or_non_string(bad_query):
    with pytest.raises(ValueError, match="chaîne non vide"):
        validate_query(bad_query)


def test_format_query_strips_and_adds_e5_query_prefix():
    assert format_query("  Quelles sont les destinations interdites ? \n") == (
        "query: Quelles sont les destinations interdites ?"
    )


@pytest.mark.parametrize("bad_k", [0, -1, True, False, 2.5, "3", None])
def test_validate_top_k_rejects_non_positive_or_non_int(bad_k):
    with pytest.raises(ValueError, match="entier strictement positif"):
        validate_top_k(bad_k)


def test_validate_top_k_rejects_k_exceeding_corpus_size():
    assert validate_top_k(3, total_chunks=3) == 3
    with pytest.raises(ValueError, match="dépasse le nombre de chunks"):
        validate_top_k(4, total_chunks=3)


def test_validate_query_length_checks_tokens_without_truncation():
    count = validate_query_length(
        "Quelle est la hauteur maximale ?",
        FakeTokenizer([1, 2, 3, 4]),
        max_sequence_tokens=10,
    )
    assert count == 4


def test_validate_query_length_rejects_overlong_query():
    with pytest.raises(ValueError, match="dépasse la limite"):
        validate_query_length(
            "Question trop longue",
            FakeTokenizer([1, 2, 3, 4, 5]),
            max_sequence_tokens=4,
        )


def test_encode_query_uses_query_prefix_and_normalized_vector():
    vec = np.asarray([[0.6, 0.8]], dtype=np.float32)
    model = FakeQueryModel(vec)
    encoded = encode_query("Quelles sont les règles de hauteur ?", model, expected_dimension=2)

    assert encoded.shape == (1, 2)
    assert encoded.dtype == np.float32
    assert encoded.flags.c_contiguous
    assert model.inputs == ["query: Quelles sont les règles de hauteur ?"]
    assert model.kwargs["normalize_embeddings"] is True
    assert model.kwargs["batch_size"] == 1


def test_validate_index_metadata_accepts_valid_manifest(sample_chunks):
    metadata = build_metadata(
        chunks=sample_chunks,
        input_path="data/chunked/um8_chunks.json",
        input_sha256="b" * 64,
        faiss_version="1.15.1",
        sentence_transformers_version="6.1.0",
    )
    mapping = validate_index_metadata(
        metadata=metadata,
        chunks=sample_chunks,
        index_ntotal=3,
        index_dimension=EMBEDDING_DIMENSION,
        expected_chunks_sha256="b" * 64,
    )
    assert mapping == ["chunk-1", "chunk-2", "chunk-3"]


@pytest.mark.parametrize(
    "mutator,error_pattern",
    [
        (lambda m: m["embedding"].update(model_id="other/model"), "Modèle d'index incompatible"),
        (
            lambda m: m["embedding"].update(model_revision="deadbeef"),
            "Révision du modèle incompatible",
        ),
        (lambda m: m["embedding"].update(dimension=768), "Dimension déclarée incompatible"),
        (lambda m: m["embedding"].update(normalized_l2=False), "normalisés en norme L2"),
        (
            lambda m: m["embedding"].update(query_prefix_for_phase_5="passage: "),
            "Préfixe de requête incompatible",
        ),
        (lambda m: m["index"].update(type="IndexFlatL2"), "IndexFlatIP requis"),
        (lambda m: m["input"].update(sha256="c" * 64), "SHA-256"),
        (
            lambda m: m.update(vector_to_chunk_id=["chunk-1", "chunk-2"]),
            "ne correspond pas aux chunks",
        ),
        (
            lambda m: m.update(vector_to_chunk_id=["chunk-2", "chunk-1", "chunk-3"]),
            "ne correspond pas aux chunks",
        ),
    ],
)
def test_validate_index_metadata_rejects_mismatched_provenance(
    sample_chunks, mutator, error_pattern
):
    metadata = build_metadata(
        chunks=sample_chunks,
        input_path="data/chunked/um8_chunks.json",
        input_sha256="b" * 64,
        faiss_version="1.15.1",
        sentence_transformers_version="6.1.0",
    )
    mutator(metadata)
    with pytest.raises(ValueError, match=error_pattern):
        validate_index_metadata(
            metadata=metadata,
            chunks=sample_chunks,
            index_ntotal=3,
            index_dimension=EMBEDDING_DIMENSION,
            expected_chunks_sha256="b" * 64,
        )


def test_validate_index_metadata_rejects_faiss_count_or_dimension_mismatch(sample_chunks):
    metadata = build_metadata(
        chunks=sample_chunks,
        input_path="data/chunked/um8_chunks.json",
        input_sha256="b" * 64,
        faiss_version="1.15.1",
        sentence_transformers_version="6.1.0",
    )
    with pytest.raises(ValueError, match="Nombre de vecteurs FAISS"):
        validate_index_metadata(
            metadata=metadata,
            chunks=sample_chunks,
            index_ntotal=2,
            index_dimension=EMBEDDING_DIMENSION,
        )
    with pytest.raises(ValueError, match="Dimension FAISS incorrecte"):
        validate_index_metadata(
            metadata=metadata,
            chunks=sample_chunks,
            index_ntotal=3,
            index_dimension=128,
        )


def test_search_index_orders_results_and_resolves_vector_to_chunk_id(sample_chunks):
    # Deliberately map vector positions in reverse chunk order to verify lookup via vector_to_chunk_id.
    vector_to_chunk_id = ["chunk-3", "chunk-2", "chunk-1"]
    index = FakeSearchIndex(
        np.asarray(
            [
                [1.0, 0.0],  # pos 0 -> chunk-3
                [0.6, 0.8],  # pos 1 -> chunk-2
                [0.0, 1.0],  # pos 2 -> chunk-1
            ],
            dtype=np.float32,
        )
    )
    query_vec = np.asarray([[0.6, 0.8]], dtype=np.float32)

    results = search_index(
        query_vector=query_vec,
        index=index,
        chunks=sample_chunks,
        vector_to_chunk_id=vector_to_chunk_id,
        top_k=2,
        expected_dimension=2,
    )

    assert [item["rank"] for item in results] == [1, 2]
    assert [item["chunk_id"] for item in results] == ["chunk-2", "chunk-1"]
    assert results[0]["section_number"] == "1.2"
    assert results[0]["pages"] == [306]
    assert results[0]["score"] == pytest.approx(1.0, abs=1e-5)
    assert results[1]["section_number"] == "1.1"
    assert results[1]["score"] == pytest.approx(0.8, abs=1e-5)


def test_search_index_rejects_out_of_bounds_faiss_index(sample_chunks):
    class BadFaissIndex:
        def search(self, query_vectors, top_k):
            return np.asarray([[0.9]], dtype=np.float32), np.asarray([[-1]], dtype=np.int64)

    with pytest.raises(RuntimeError, match="hors limites"):
        search_index(
            query_vector=np.asarray([[1.0, 0.0]], dtype=np.float32),
            index=BadFaissIndex(),
            chunks=sample_chunks,
            vector_to_chunk_id=["chunk-1", "chunk-2", "chunk-3"],
            top_k=1,
            expected_dimension=2,
        )


def test_retrieve_for_query_returns_complete_payload_and_formats_report(sample_chunks):
    index = FakeSearchIndex(
        np.asarray(
            [
                [0.0, 1.0],
                [0.0, 1.0],
                [1.0, 0.0],
            ],
            dtype=np.float32,
        )
    )
    model = FakeQueryModel(np.asarray([[1.0, 0.0]], dtype=np.float32))
    payload = retrieve_for_query(
        query="Quelle est la hauteur maximale ?",
        model=model,
        index=index,
        chunks=sample_chunks,
        vector_to_chunk_id=["chunk-1", "chunk-2", "chunk-3"],
        top_k=2,
        tokenizer=FakeTokenizer([10, 20, 30, 40, 50]),
        max_sequence_tokens=16,
        expected_dimension=2,
    )

    assert payload["query"] == "Quelle est la hauteur maximale ?"
    assert payload["formatted_query"] == f"{QUERY_PREFIX}Quelle est la hauteur maximale ?"
    assert payload["query_tokens"] == 5
    assert payload["model_id"] == MODEL_ID
    assert payload["model_revision"] == MODEL_REVISION
    assert payload["results"][0]["chunk_id"] == "chunk-3"
    assert payload["results"][0]["pages"] == [327, 328]

    report = format_console_report(payload)
    assert "article 2.2.1 — Hauteur maximale des constructions (partie 1/2)" in report
    assert "pages PDF : 327, 328" in report


def test_load_artifacts_validates_files_and_sha256(sample_chunks):
    base_tmp = Path(__file__).resolve().parents[1] / ".pytest_tmp"
    base_tmp.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base_tmp) as tmp_dir:
        tmp_path = Path(tmp_dir)
        chunks_path = tmp_path / "chunks.json"
        index_path = tmp_path / "um8.faiss"
        metadata_path = tmp_path / "metadata.json"

        chunks_path.write_text(json.dumps({"chunks": sample_chunks}), encoding="utf-8")
        index_path.write_bytes(b"fake-faiss")

        metadata = build_metadata(
            chunks=sample_chunks,
            input_path=str(chunks_path),
            input_sha256=sha256_file(chunks_path),
            faiss_version="1.15.1",
            sentence_transformers_version="6.1.0",
        )
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

        class FakeFaissModule:
            @staticmethod
            def read_index(path):
                assert path == str(index_path)
                return FakeSearchIndex(np.ones((3, EMBEDDING_DIMENSION), dtype=np.float32))

        loaded_chunks, loaded_index, _, mapping = load_artifacts(
            chunks_path, index_path, metadata_path, FakeFaissModule
        )
        assert len(loaded_chunks) == 3
        assert loaded_index.ntotal == 3
        assert mapping == ["chunk-1", "chunk-2", "chunk-3"]


def test_load_embedding_model_prefers_local_cache_and_falls_back_when_missing():
    calls = []

    class FakeST:
        max_seq_length = 512

        def __init__(self, model_id, **kwargs):
            calls.append((model_id, kwargs))
            if kwargs.get("local_files_only") is True:
                raise OSError("not in local cache yet")

        def get_embedding_dimension(self):
            return EMBEDDING_DIMENSION

    model = load_embedding_model(FakeST)
    assert isinstance(model, FakeST)
    assert len(calls) == 2
    assert calls[0][1]["local_files_only"] is True
    assert calls[1][1]["local_files_only"] is False
