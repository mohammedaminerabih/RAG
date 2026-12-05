#!/usr/bin/env python3
"""Unit tests for Hybrid Retrieval (Dense FAISS + BM25 Okapi with RRF)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from hybrid_retrieval import (
    HybridRetriever,
    reciprocal_rank_fusion,
)


def test_reciprocal_rank_fusion_basic_scoring() -> None:
    dense_ids = ["chunk_A", "chunk_B", "chunk_C"]
    bm25_ids = ["chunk_B", "chunk_A", "chunk_D"]

    # RRF with k=60
    # chunk_A: rank_dense=1 (1/61), rank_bm25=2 (1/62) -> 1/61 + 1/62 = 0.016393 + 0.016129 = 0.032522
    # chunk_B: rank_dense=2 (1/62), rank_bm25=1 (1/61) -> 1/62 + 1/61 = 0.032522
    # chunk_C: rank_dense=3 (1/63), absent from bm25 -> 1/63 = 0.015873
    # chunk_D: absent from dense, rank_bm25=3 (1/63) -> 1/63 = 0.015873
    fused = reciprocal_rank_fusion(dense_ids, bm25_ids, rrf_k=60)

    fused_ids = [item[0] for item in fused]
    assert len(fused_ids) == 4
    # Chunks present in both lists must rank ahead of single-list chunks
    assert set(fused_ids[:2]) == {"chunk_A", "chunk_B"}
    assert set(fused_ids[2:]) == {"chunk_C", "chunk_D"}

    scores = {item[0]: item[1] for item in fused}
    assert scores["chunk_A"] > scores["chunk_C"]
    assert scores["chunk_B"] > scores["chunk_D"]


def test_reciprocal_rank_fusion_rejects_invalid_k() -> None:
    with pytest.raises(ValueError, match="rrf_k doit être un entier positif"):
        reciprocal_rank_fusion(["a"], ["b"], rrf_k=0)


def test_reciprocal_rank_fusion_weights() -> None:
    dense_ids = ["chunk_A", "chunk_B"]
    bm25_ids = ["chunk_B", "chunk_A"]

    # Giving heavy weight to dense
    fused_dense_heavy = reciprocal_rank_fusion(
        dense_ids, bm25_ids, rrf_k=60, dense_weight=10.0, bm25_weight=1.0
    )
    # chunk_A was #1 in dense, so chunk_A must win comfortably
    assert fused_dense_heavy[0][0] == "chunk_A"

    # Giving heavy weight to BM25
    fused_bm25_heavy = reciprocal_rank_fusion(
        dense_ids, bm25_ids, rrf_k=60, dense_weight=1.0, bm25_weight=10.0
    )
    # chunk_B was #1 in BM25, so chunk_B must win comfortably
    assert fused_bm25_heavy[0][0] == "chunk_B"


def test_hybrid_retriever_modes_and_schema() -> None:
    # Synthetic chunks
    chunks = [
        {
            "id": "UM8-1.1-01",
            "section_number": "1.1",
            "title": "Généralités",
            "content": "Le présent règlement s'applique à la zone UM8.",
            "metadata": {"pages": [303]},
        },
        {
            "id": "UM8-1.2-01",
            "section_number": "1.2",
            "title": "Interdictions",
            "content": "Sont interdites les activités industrielles polluantes.",
            "metadata": {"pages": [304]},
        },
    ]

    class FakeTokenizer:
        def __call__(self, texts, **kwargs):
            return {"input_ids": [[1, 2, 3]]}

    class FakeEmbeddingModel:
        tokenizer = FakeTokenizer()

        def encode(self, texts, **kwargs):
            import numpy as np

            # Return normalized 384-d vector
            v = np.zeros((1, 384), dtype=np.float32)
            v[0, 0] = 1.0
            return v

    class FakeIndex:
        def search(self, query_vec, k):
            import numpy as np

            scores = np.array([[0.95, 0.85]], dtype=np.float32)[:, :k]
            indices = np.array([[0, 1]], dtype=np.int64)[:, :k]
            return scores, indices

    retriever = HybridRetriever(
        chunks=chunks,
        index=FakeIndex(),
        vector_to_id=["UM8-1.1-01", "UM8-1.2-01"],
        embedding_model=FakeEmbeddingModel(),
    )

    # Test hybrid mode
    results_hybrid = retriever.retrieve("activités industrielles", top_k=2, mode="hybrid")
    assert len(results_hybrid) == 2
    top1 = results_hybrid[0]
    assert "chunk_id" in top1
    assert "section_number" in top1
    assert "fusion_details" in top1
    assert "dense_rank" in top1["fusion_details"]
    assert "bm25_rank" in top1["fusion_details"]

    # Test bm25 mode
    results_bm25 = retriever.retrieve("activités industrielles", top_k=1, mode="bm25")
    assert len(results_bm25) == 1
    assert results_bm25[0]["chunk_id"] == "UM8-1.2-01"

    # Test dense mode
    results_dense = retriever.retrieve("règlement", top_k=1, mode="dense")
    assert len(results_dense) == 1
    assert results_dense[0]["chunk_id"] == "UM8-1.1-01"
