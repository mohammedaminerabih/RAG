#!/usr/bin/env python3
"""
Hybrid Retrieval combining FAISS dense vector search and BM25 Okapi lexical search.

Supports:
- Reciprocal Rank Fusion (RRF) (default, scale-invariant)
- Linear Score Combination with min-max normalization
- Standalone CLI query interface matching src/retrieve.py
"""

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Literal

import numpy as np

from bm25 import BM25Okapi, build_bm25_from_chunks
from build_index import sha256_file, validate_chunks
from embedding_config import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_INDEX_PATH,
    DEFAULT_METADATA_PATH,
    DEFAULT_TOP_K,
    EMBEDDING_DIMENSION,
    MAX_SEQUENCE_TOKENS,
    MODEL_ID,
    MODEL_REVISION,
)
from retrieve import (
    encode_query,
    format_console_report,
    load_artifacts,
    load_embedding_model,
    search_index,
    validate_query,
    validate_query_length,
    validate_top_k,
)

DEFAULT_RRF_K = 60
DEFAULT_DENSE_WEIGHT = 1.0
DEFAULT_BM25_WEIGHT = 1.0


def reciprocal_rank_fusion(
    ranked_dense_ids: list[str],
    ranked_bm25_ids: list[str],
    rrf_k: int = DEFAULT_RRF_K,
    dense_weight: float = DEFAULT_DENSE_WEIGHT,
    bm25_weight: float = DEFAULT_BM25_WEIGHT,
) -> list[tuple[str, float, dict[str, Any]]]:
    """
    Fuse two ranked lists using Reciprocal Rank Fusion (RRF).
    
    RRF(d) = (w_dense / (k + rank_dense(d))) + (w_bm25 / (k + rank_bm25(d)))
    
    Ranks are 1-based.
    
    Returns:
        list of tuples: (chunk_id, rrf_score, details_dict) sorted descending by rrf_score.
    """
    if rrf_k < 1:
        raise ValueError(f"rrf_k doit être un entier positif (reçu {rrf_k}).")

    dense_ranks = {cid: rank + 1 for rank, cid in enumerate(ranked_dense_ids)}
    bm25_ranks = {cid: rank + 1 for rank, cid in enumerate(ranked_bm25_ids)}

    all_ids = set(dense_ranks.keys()) | set(bm25_ranks.keys())
    fused: list[tuple[str, float, dict[str, Any]]] = []

    # Large penalty rank for documents missing from a list (or absent)
    # Standard Cormack 2009: if document is absent, it receives 0 contribution from that list
    for cid in all_ids:
        r_dense = dense_ranks.get(cid)
        r_bm25 = bm25_ranks.get(cid)

        score_dense = (dense_weight / (rrf_k + r_dense)) if r_dense is not None else 0.0
        score_bm25 = (bm25_weight / (rrf_k + r_bm25)) if r_bm25 is not None else 0.0
        total_rrf = score_dense + score_bm25

        details = {
            "dense_rank": r_dense,
            "bm25_rank": r_bm25,
            "dense_rrf_component": round(score_dense, 6),
            "bm25_rrf_component": round(score_bm25, 6),
        }
        fused.append((cid, total_rrf, details))

    # Tie-breaking on chunk_id for deterministic ranking
    fused.sort(key=lambda item: (item[1], -(item[2]["dense_rank"] or 9999), item[0]), reverse=True)
    return fused


class HybridRetriever:
    """Combines dense FAISS retrieval and lexical BM25 retrieval."""

    def __init__(
        self,
        chunks: list[dict[str, Any]],
        index: Any,
        vector_to_id: list[str],
        embedding_model: Any,
        bm25_model: BM25Okapi | None = None,
        rrf_k: int = DEFAULT_RRF_K,
        dense_weight: float = DEFAULT_DENSE_WEIGHT,
        bm25_weight: float = DEFAULT_BM25_WEIGHT,
    ):
        self.chunks = validate_chunks(chunks)
        self.chunks_by_id = {c["id"]: c for c in self.chunks}
        self.index = index
        self.vector_to_id = vector_to_id
        self.embedding_model = embedding_model
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight

        if bm25_model is not None:
            self.bm25 = bm25_model
        else:
            self.bm25 = build_bm25_from_chunks(self.chunks)

    def retrieve(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        mode: Literal["hybrid", "dense", "bm25"] = "hybrid",
    ) -> list[dict[str, Any]]:
        """
        Execute retrieval for a query in hybrid, dense, or bm25 mode.
        
        Returns a list of result dictionaries structured identically to retrieve_for_query.
        """
        valid_query = validate_query(query)
        total_chunks = len(self.chunks)
        valid_top_k = validate_top_k(top_k, total_chunks=total_chunks)

        # 1. Dense retrieval
        dense_ranked_ids: list[str] = []
        dense_scores_by_id: dict[str, float] = {}
        if mode in {"hybrid", "dense"}:
            validate_query_length(valid_query, self.embedding_model.tokenizer)
            query_vector = encode_query(valid_query, self.embedding_model)
            # Retrieve all chunks to ensure complete ranking for RRF fusion
            dense_results = search_index(
                query_vector=query_vector,
                index=self.index,
                chunks=self.chunks,
                vector_to_chunk_id=self.vector_to_id,
                top_k=total_chunks,
            )
            for res in dense_results:
                cid = res["chunk_id"]
                dense_ranked_ids.append(cid)
                dense_scores_by_id[cid] = float(res["score"])

        # 2. BM25 retrieval
        bm25_ranked_ids: list[str] = []
        bm25_scores_by_id: dict[str, float] = {}
        if mode in {"hybrid", "bm25"}:
            bm25_results = self.bm25.rank(valid_query, top_k=total_chunks)
            for cid, score, _ in bm25_results:
                bm25_ranked_ids.append(cid)
                bm25_scores_by_id[cid] = float(score)

        # 3. Mode dispatch
        final_ranked_items: list[tuple[str, float, dict[str, Any]]] = []
        if mode == "dense":
            for rank, cid in enumerate(dense_ranked_ids[:valid_top_k], start=1):
                score = dense_scores_by_id[cid]
                details = {"dense_rank": rank, "dense_score": round(score, 4)}
                final_ranked_items.append((cid, score, details))
        elif mode == "bm25":
            for rank, cid in enumerate(bm25_ranked_ids[:valid_top_k], start=1):
                score = bm25_scores_by_id[cid]
                details = {"bm25_rank": rank, "bm25_score": round(score, 4)}
                final_ranked_items.append((cid, score, details))
        else:  # hybrid RRF
            fused = reciprocal_rank_fusion(
                dense_ranked_ids,
                bm25_ranked_ids,
                rrf_k=self.rrf_k,
                dense_weight=self.dense_weight,
                bm25_weight=self.bm25_weight,
            )
            for cid, rrf_score, details in fused[:valid_top_k]:
                details["dense_score"] = round(dense_scores_by_id.get(cid, 0.0), 4)
                details["bm25_score"] = round(bm25_scores_by_id.get(cid, 0.0), 4)
                final_ranked_items.append((cid, rrf_score, details))

        # 4. Format outputs
        results: list[dict[str, Any]] = []
        for rank, (cid, score, details) in enumerate(final_ranked_items, start=1):
            chunk = self.chunks_by_id[cid]
            meta = dict(chunk.get("metadata", {}))
            pages = list(meta.get("pages", []))
            content = chunk.get("content") or chunk.get("text", "")
            record = {
                "rank": rank,
                "score": round(float(score), 6 if mode == "hybrid" else 4),
                "id": chunk["id"],
                "chunk_id": chunk["id"],
                "section_number": chunk["section_number"],
                "title": chunk["title"],
                "pages": pages,
                "pdf_page_start": pages[0] if pages else None,
                "pdf_page_end": pages[-1] if pages else None,
                "content": content,
                "text": content,
                "character_length": len(content),
                "metadata": meta,
                "fusion_details": details,
            }
            results.append(record)

        return results


def format_text_preview(text: str, max_chars: int = 140) -> str:
    """Return a single-line preview of chunk text."""
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[:max_chars].rstrip() + "..."


def format_hybrid_report(payload: dict[str, Any], preview_chars: int = 140) -> str:
    """Format hybrid retrieval output into an inspectable console report."""
    query = payload["query"]
    mode = payload["mode"]
    total = payload["total_chunks"]
    results = payload["results"]

    lines = [
        "=" * 70,
        f"Recherche {mode.upper()} PLUi UM8 — {len(results)} résultat(s) / {total} chunks",
        f"Question : {query}",
        "=" * 70,
    ]
    for item in results:
        rank = item["rank"]
        score = item["score"]
        cid = item["id"]
        sec = item["section_number"]
        title = item["title"]
        pages = (
            f"p. {item['pdf_page_start']}"
            if item["pdf_page_start"] == item["pdf_page_end"]
            else f"p. {item['pdf_page_start']}-{item['pdf_page_end']}"
        )
        fusion = item.get("fusion_details", {})
        if mode == "hybrid":
            detail_str = (
                f"[RRF={score:.5f} | Dense #={fusion.get('dense_rank')} (s={fusion.get('dense_score')}) | "
                f"BM25 #={fusion.get('bm25_rank')} (s={fusion.get('bm25_score')})]"
            )
        else:
            detail_str = f"[Score={score:.4f}]"

        lines.append(f"#{rank} {detail_str} Chunk {cid} ({sec} {title}, {pages})")
        lines.append(f"   {format_text_preview(item['text'], preview_chars)}")
        lines.append("-" * 70)
    return "\n".join(lines)


def main() -> None:
    """CLI entrypoint for hybrid retrieval."""
    parser = argparse.ArgumentParser(
        description="Recherche hybride (dense FAISS + BM25 Okapi) sur le règlement UM8."
    )
    parser.add_argument("query", help="Question en langage naturel.")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Nombre de chunks retournés.")
    parser.add_argument(
        "--mode",
        choices=["hybrid", "dense", "bm25"],
        default="hybrid",
        help="Mode de recherche (défaut : hybrid).",
    )
    parser.add_argument(
        "--rrf-k",
        type=int,
        default=DEFAULT_RRF_K,
        help=f"Constante k de lissage RRF (défaut : {DEFAULT_RRF_K}).",
    )
    parser.add_argument(
        "--chunks",
        default=DEFAULT_CHUNKS_PATH,
        help="Chemin vers le corpus JSON des chunks.",
    )
    parser.add_argument(
        "--index",
        default=DEFAULT_INDEX_PATH,
        help="Chemin vers l'index binaire FAISS.",
    )
    parser.add_argument(
        "--metadata",
        default=DEFAULT_METADATA_PATH,
        help="Chemin vers les métadonnées de l'index.",
    )
    parser.add_argument("--json", action="store_true", help="Sortie structurée en JSON brut.")

    args = parser.parse_args()

    # Reconfigure stdout to UTF-8 on Windows
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    import faiss
    from sentence_transformers import SentenceTransformer

    chunks, index, _, vector_to_id = load_artifacts(
        chunks_path=Path(args.chunks),
        index_path=Path(args.index),
        metadata_path=Path(args.metadata),
        faiss_module=faiss,
    )
    model = load_embedding_model(SentenceTransformer)
    retriever = HybridRetriever(
        chunks=chunks,
        index=index,
        vector_to_id=vector_to_id,
        embedding_model=model,
        rrf_k=args.rrf_k,
    )

    results = retriever.retrieve(args.query, top_k=args.top_k, mode=args.mode)
    payload = {
        "query": args.query,
        "mode": args.mode,
        "total_chunks": len(chunks),
        "top_k": args.top_k,
        "results": results,
    }

    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(format_hybrid_report(payload))


if __name__ == "__main__":
    main()
