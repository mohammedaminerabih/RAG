#!/usr/bin/env python3
# evaluation finale sur le jeu de test gele (phase 7, derniere etape)
# la methode retenue (hybride) a ete choisie sur le jeu dev uniquement ;
# ce script la mesure une fois sur le test, avec dense et bm25 comme references.

import json
import os
import sys
from pathlib import Path
from typing import Any

from build_index import sha256_file
from embedding_config import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_DEV_QUESTIONS_PATH,
    DEFAULT_EVAL_KS,
    DEFAULT_INDEX_PATH,
    DEFAULT_METADATA_PATH,
    DEFAULT_TEST_QUESTIONS_PATH,
)
from evaluate_retrieval import (
    evaluate_dataset,
    validate_disjoint_splits,
    validate_evaluation_dataset,
)

DEV_DECISION_PATH = "results/retrieval_comparison_dev.json"
OUTPUT_PATH = "results/um8_test_final_comparison.json"
METHODS = ("dense", "bm25", "hybrid")


def load_dev_decision(path: Path) -> dict[str, Any]:
    # refuse de tourner si le choix de methode n'a pas ete fige sur le dev avant
    with path.open("r", encoding="utf-8") as file:
        comparison = json.load(file)
    decision = comparison.get("decision") or {}
    if comparison.get("dataset", {}).get("split") != "dev" or "hybrid_retained" not in decision:
        raise ValueError("décision dev absente : lancer compare_retrieval.py d'abord.")
    return {
        "retained_method": "hybrid" if decision["hybrid_retained"] else "dense",
        "decided_on": "dev",
        "decision_date": comparison.get("comparison_date"),
    }


def summarize(
    reports: dict[str, dict[str, Any]], ks: tuple[int, ...]
) -> dict[str, dict[str, float]]:
    # extrait les metriques principales de chaque methode
    table: dict[str, dict[str, float]] = {}
    for method, report in reports.items():
        metrics = report["metrics"]
        row = {f"recall@{k}": metrics["recall_at_k"][str(k)] for k in ks}
        row["mrr"] = metrics["mrr"]
        table[method] = row
    return table


def per_question_ranks(reports: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    # rang du premier chunk pertinent par question, pour voir ou l'hybride gagne ou perd
    first = next(iter(reports.values()))["questions"]
    rows = []
    for index, record in enumerate(first):
        if not record.get("answerable", True):
            continue
        rows.append(
            {
                "id": record["id"],
                "ranks": {
                    method: report["questions"][index].get("first_relevant_chunk_rank")
                    for method, report in reports.items()
                },
            }
        )
    return rows


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    project_root = Path(__file__).resolve().parents[1]
    os.chdir(project_root)
    os.environ.setdefault("HF_HOME", str(project_root / ".cache" / "huggingface"))

    import faiss
    from sentence_transformers import SentenceTransformer

    from hybrid_retrieval import HybridRetriever
    from retrieve import load_artifacts, load_embedding_model

    decision = load_dev_decision(Path(DEV_DECISION_PATH))
    chunks, index, _, vector_to_id = load_artifacts(
        chunks_path=Path(DEFAULT_CHUNKS_PATH),
        index_path=Path(DEFAULT_INDEX_PATH),
        metadata_path=Path(DEFAULT_METADATA_PATH),
        faiss_module=faiss,
    )
    with open(DEFAULT_TEST_QUESTIONS_PATH, encoding="utf-8") as file:
        test_data = validate_evaluation_dataset(json.load(file), chunks, expected_split="test")
    with open(DEFAULT_DEV_QUESTIONS_PATH, encoding="utf-8") as file:
        dev_data = validate_evaluation_dataset(json.load(file), chunks, expected_split="dev")
    validate_disjoint_splits(dev_data, test_data)
    if not test_data.get("frozen"):
        raise ValueError("le jeu de test doit être gelé (frozen) avant l'évaluation finale.")

    retriever = HybridRetriever(
        chunks=chunks,
        index=index,
        vector_to_id=vector_to_id,
        embedding_model=load_embedding_model(SentenceTransformer),
    )
    ks = tuple(DEFAULT_EVAL_KS)
    reports: dict[str, dict[str, Any]] = {}
    for method in METHODS:
        reports[method] = evaluate_dataset(
            dataset=test_data,
            chunks=chunks,
            retriever_fn=lambda q, depth, m=method: retriever.retrieve(
                query=q, top_k=depth, mode=m
            ),
            ks=ks,
            dataset_path=DEFAULT_TEST_QUESTIONS_PATH,
            dataset_sha256=sha256_file(Path(DEFAULT_TEST_QUESTIONS_PATH)),
            chunks_sha256=sha256_file(Path(DEFAULT_CHUNKS_PATH)),
            method_name=f"um8_{method}_test",
        )

    summary = summarize(reports, ks)
    output = {
        "schema_version": 1,
        "split": "test",
        "dataset_sha256": sha256_file(Path(DEFAULT_TEST_QUESTIONS_PATH)),
        "decision": decision,
        "summary": summary,
        "per_question_ranks": per_question_ranks(reports),
        "full_reports": reports,
    }
    Path(OUTPUT_PATH).write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")

    retained = decision["retained_method"]
    print(f"Méthode retenue sur le dev ({decision['decision_date']}) : {retained}")
    header = "méthode  " + "  ".join(f"{name:>9}" for name in summary[retained])
    print(header)
    for method, row in summary.items():
        marker = " <- retenue" if method == retained else ""
        print(f"{method:<8} " + "  ".join(f"{value:>9.3f}" for value in row.values()) + marker)
    print(f"Résultats sauvegardés : {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
