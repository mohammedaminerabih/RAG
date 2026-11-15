#!/usr/bin/env python3
"""
Compare Dense, BM25, and Hybrid (Dense + BM25 RRF) retrieval on the UM8 Development Set.

Implements Phase 7:
- Evaluates Dense, BM25, and Hybrid on the exact same ground truth
- Measures chunk-level and article-level Recall@k (k=1,3,5,10) and MRR
- Analyzes question-by-question rank variations (e.g. DEV-04, DEV-05)
- Records formal comparison report and engineering decision
"""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from typing import Any

from build_index import sha256_file, validate_chunks
from embedding_config import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_DEV_QUESTIONS_PATH,
    DEFAULT_EVAL_KS,
    DEFAULT_INDEX_PATH,
    DEFAULT_METADATA_PATH,
)
from evaluate_retrieval import (
    evaluate_dataset,
    format_evaluation_summary,
    validate_evaluation_dataset,
    validate_ks,
)
from hybrid_retrieval import HybridRetriever
from retrieve import load_artifacts, load_embedding_model

DEFAULT_COMPARISON_OUTPUT_PATH = "results/retrieval_comparison_dev.json"


def compare_retrieval_methods_on_dev(
    dataset_path: str = DEFAULT_DEV_QUESTIONS_PATH,
    chunks_path: str = DEFAULT_CHUNKS_PATH,
    index_path: str = DEFAULT_INDEX_PATH,
    metadata_path: str = DEFAULT_METADATA_PATH,
    output_path: str = DEFAULT_COMPARISON_OUTPUT_PATH,
    ks: tuple[int, ...] = DEFAULT_EVAL_KS,
) -> dict[str, Any]:
    """Run Dense, BM25, and Hybrid evaluation side-by-side on the development set."""
    import faiss
    from sentence_transformers import SentenceTransformer

    # 1. Load artifacts and models
    chunks, index, _, vector_to_id = load_artifacts(
        chunks_path=Path(chunks_path),
        index_path=Path(index_path),
        metadata_path=Path(metadata_path),
        faiss_module=faiss,
    )
    chunks_sha256 = sha256_file(Path(chunks_path))
    dataset_sha256 = sha256_file(Path(dataset_path))

    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset_content = json.load(f)

    validated_dataset = validate_evaluation_dataset(
        dataset_content, chunks, expected_split="dev"
    )

    model = load_embedding_model(SentenceTransformer)
    retriever = HybridRetriever(
        chunks=chunks,
        index=index,
        vector_to_id=vector_to_id,
        embedding_model=model,
    )

    # 2. Evaluate each method using evaluate_dataset
    methods = ["dense", "bm25", "hybrid"]
    eval_reports: dict[str, dict[str, Any]] = {}

    for method in methods:
        def retriever_fn(q: str, depth: int, m: str = method) -> list[dict[str, Any]]:
            return retriever.retrieve(query=q, top_k=depth, mode=m)

        report = evaluate_dataset(
            dataset=validated_dataset,
            chunks=chunks,
            retriever_fn=retriever_fn,
            ks=ks,
            dataset_path=dataset_path,
            dataset_sha256=dataset_sha256,
            chunks_sha256=chunks_sha256,
            method_name=f"um8_{method}_dev",
        )
        eval_reports[method] = report

    # 3. Question-level delta analysis (Answerable questions)
    answerable_qids = [
        q["id"] for q in validated_dataset["questions"] if q.get("answerable") is True
    ]

    question_comparisons: list[dict[str, Any]] = []
    for qid in answerable_qids:
        dense_rec = next(
            r for r in eval_reports["dense"]["questions"] if r["id"] == qid
        )
        bm25_rec = next(
            r for r in eval_reports["bm25"]["questions"] if r["id"] == qid
        )
        hybrid_rec = next(
            r for r in eval_reports["hybrid"]["questions"] if r["id"] == qid
        )

        r_dense = dense_rec.get("first_relevant_chunk_rank")
        r_bm25 = bm25_rec.get("first_relevant_chunk_rank")
        r_hybrid = hybrid_rec.get("first_relevant_chunk_rank")

        # Rank movement of hybrid vs dense
        if r_dense is None and r_hybrid is not None:
            movement = "improved"
        elif r_dense is not None and r_hybrid is None:
            movement = "degraded"
        elif r_hybrid < r_dense:
            movement = "improved"
        elif r_hybrid > r_dense:
            movement = "degraded"
        else:
            movement = "identical"

        item = {
            "question_id": qid,
            "question": dense_rec["question"],
            "expected_chunks": dense_rec["expected_chunk_ids"],
            "expected_sections": dense_rec["expected_section_numbers"],
            "ranks": {
                "dense": r_dense,
                "bm25": r_bm25,
                "hybrid": r_hybrid,
            },
            "top1_chunk": {
                "dense": dense_rec["top_retrieved"][0]["chunk_id"] if dense_rec.get("top_retrieved") else None,
                "bm25": bm25_rec["top_retrieved"][0]["chunk_id"] if bm25_rec.get("top_retrieved") else None,
                "hybrid": hybrid_rec["top_retrieved"][0]["chunk_id"] if hybrid_rec.get("top_retrieved") else None,
            },
            "hybrid_vs_dense": movement,
        }
        question_comparisons.append(item)

    # 4. Formulate engineering decision based on empirical metrics
    dense_metrics = eval_reports["dense"]["metrics"]
    bm25_metrics = eval_reports["bm25"]["metrics"]
    hybrid_metrics = eval_reports["hybrid"]["metrics"]

    improved_count = sum(1 for q in question_comparisons if q["hybrid_vs_dense"] == "improved")
    degraded_count = sum(1 for q in question_comparisons if q["hybrid_vs_dense"] == "degraded")
    identical_count = sum(1 for q in question_comparisons if q["hybrid_vs_dense"] == "identical")

    decision = {
        "hybrid_retained": hybrid_metrics["mrr"] >= dense_metrics["mrr"] and degraded_count == 0,
        "improved_questions_count": improved_count,
        "degraded_questions_count": degraded_count,
        "identical_questions_count": identical_count,
        "dense_mrr": dense_metrics["mrr"],
        "bm25_mrr": bm25_metrics["mrr"],
        "hybrid_mrr": hybrid_metrics["mrr"],
        "dense_recall_at_1": dense_metrics["recall_at_k"]["1"],
        "hybrid_recall_at_1": hybrid_metrics["recall_at_k"]["1"],
    }

    comparison_payload = {
        "schema_version": 1,
        "comparison_date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset": {
            "dataset_id": validated_dataset["dataset_id"],
            "split": "dev",
            "path": dataset_path,
            "sha256": dataset_sha256,
        },
        "summary_table": {
            "metric": [
                "Recall@1 (chunk)",
                "Recall@3 (chunk)",
                "Recall@5 (chunk)",
                "Recall@10 (chunk)",
                "MRR (chunk)",
                "Recall@1 (article)",
                "Recall@3 (article)",
                "MRR (article)",
            ],
            "dense": [
                dense_metrics["recall_at_k"]["1"],
                dense_metrics["recall_at_k"]["3"],
                dense_metrics["recall_at_k"]["5"],
                dense_metrics["recall_at_k"]["10"],
                dense_metrics["mrr"],
                dense_metrics["section_recall_at_k"]["1"],
                dense_metrics["section_recall_at_k"]["3"],
                dense_metrics["section_mrr"],
            ],
            "bm25": [
                bm25_metrics["recall_at_k"]["1"],
                bm25_metrics["recall_at_k"]["3"],
                bm25_metrics["recall_at_k"]["5"],
                bm25_metrics["recall_at_k"]["10"],
                bm25_metrics["mrr"],
                bm25_metrics["section_recall_at_k"]["1"],
                bm25_metrics["section_recall_at_k"]["3"],
                bm25_metrics["section_mrr"],
            ],
            "hybrid": [
                hybrid_metrics["recall_at_k"]["1"],
                hybrid_metrics["recall_at_k"]["3"],
                hybrid_metrics["recall_at_k"]["5"],
                hybrid_metrics["recall_at_k"]["10"],
                hybrid_metrics["mrr"],
                hybrid_metrics["section_recall_at_k"]["1"],
                hybrid_metrics["section_recall_at_k"]["3"],
                hybrid_metrics["section_mrr"],
            ],
        },
        "decision": decision,
        "question_level_comparison": question_comparisons,
        "full_reports": {
            "dense": eval_reports["dense"],
            "bm25": eval_reports["bm25"],
            "hybrid": eval_reports["hybrid"],
        },
    }

    # Save to disk
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(comparison_payload, f, indent=2, ensure_ascii=False)

    return comparison_payload


def print_comparison_summary(comparison: dict[str, Any]) -> None:
    """Print readable side-by-side comparison table."""
    table = comparison["summary_table"]
    decision = comparison["decision"]

    print("=" * 75)
    print("  COMPARAISON RETRIEVAL PHASE 7 : DENSE vs BM25 vs HYBRIDE (JEU DEV)")
    print("=" * 75)
    header = f"{'Métrique':<24} | {'Dense':<12} | {'BM25':<12} | {'Hybride (RRF)':<14}"
    print(header)
    print("-" * 75)
    for m, d, b, h in zip(table["metric"], table["dense"], table["bm25"], table["hybrid"]):
        print(f"{m:<24} | {d:<12.4f} | {b:<12.4f} | {h:<14.4f}")
    print("=" * 75)

    print("\nAnalyse détaillée par question sur le jeu de Dev (8 répondables) :")
    for q in comparison["question_level_comparison"]:
        qid = q["question_id"]
        ranks = q["ranks"]
        mov = q["hybrid_vs_dense"]
        mov_symbol = "🟢 +" if mov == "improved" else ("🔴 -" if mov == "degraded" else "⚪ =")
        print(
            f"  {qid} [{mov_symbol} {mov:<9}] Dense: #{ranks['dense']} | BM25: #{ranks['bm25']} | Hybride: #{ranks['hybrid']}"
        )

    print("-" * 75)
    print("Bilan de la décision :")
    print(
        f"  - Questions améliorées par l'hybride : {decision['improved_questions_count']}"
    )
    print(
        f"  - Questions dégradées par l'hybride  : {decision['degraded_questions_count']}"
    )
    print(
        f"  - Questions identiques              : {decision['identical_questions_count']}"
    )
    print(
        f"  - Gain MRR : Dense={decision['dense_mrr']:.4f} -> Hybride={decision['hybrid_mrr']:.4f}"
    )
    status = "RETENUE" if decision["hybrid_retained"] else "NON RETENUE"
    print(f"  ==> Décision d'architecture : Méthode Hybride {status}")
    print("=" * 75)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare Dense, BM25, et Hybride sur le jeu de développement UM8."
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DEV_QUESTIONS_PATH,
        help="Chemin vers le jeu de questions de dev.",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_COMPARISON_OUTPUT_PATH,
        help="Chemin de sauvegarde du rapport comparatif JSON.",
    )
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    comparison = compare_retrieval_methods_on_dev(
        dataset_path=args.dataset,
        output_path=args.output,
    )
    print_comparison_summary(comparison)
    print(f"\nRapport comparatif complet sauvegardé dans : {args.output}")


if __name__ == "__main__":
    main()
