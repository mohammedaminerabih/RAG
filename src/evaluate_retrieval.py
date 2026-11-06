#!/usr/bin/env python3
"""Evaluate dense retrieval on the UM8 development and frozen test sets."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Callable

from build_index import sha256_file, validate_chunks
from embedding_config import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_DEV_QUESTIONS_PATH,
    DEFAULT_DEV_RESULTS_PATH,
    DEFAULT_EVAL_KS,
    DEFAULT_INDEX_PATH,
    DEFAULT_METADATA_PATH,
    DEFAULT_TEST_QUESTIONS_PATH,
    DEFAULT_TEST_RESULTS_PATH,
    EMBEDDING_DIMENSION,
    MAX_SEQUENCE_TOKENS,
    MODEL_ID,
    MODEL_REVISION,
)
from retrieve import (
    load_artifacts,
    load_embedding_model,
    retrieve_for_query,
    validate_query,
    validate_top_k,
)

DEFAULT_EXCLUDED_TABLE_PAGES = (322, 324)


def _normalize_question_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).casefold()


def validate_ks(ks: Any, total_chunks: int | None = None) -> tuple[int, ...]:
    """Validate and sort distinct positive evaluation cutoffs k."""
    if not isinstance(ks, (list, tuple)) or not ks:
        raise ValueError("La liste des seuils k ne peut pas être vide.")
    validated = [validate_top_k(k, total_chunks=total_chunks) for k in ks]
    if len(set(validated)) != len(validated):
        raise ValueError(f"Seuils k dupliqués : {ks}")
    return tuple(sorted(validated))


def validate_evaluation_dataset(
    dataset: Any,
    chunks: list[dict[str, Any]],
    expected_split: str | None = None,
) -> dict[str, Any]:
    """Validate evaluation questions, ground-truth chunk IDs, and scope exclusions."""
    validated_chunks = validate_chunks(chunks)
    chunks_by_id = {chunk["id"]: chunk for chunk in validated_chunks}

    if not isinstance(dataset, dict):
        raise ValueError("Le jeu d'évaluation doit être un objet JSON.")
    dataset_id = dataset.get("dataset_id")
    if not isinstance(dataset_id, str) or not dataset_id.strip():
        raise ValueError("dataset_id absent ou invalide.")
    split = dataset.get("split")
    if split not in {"dev", "test"}:
        raise ValueError(f"split invalide : {split!r}; attendu 'dev' ou 'test'.")
    if expected_split is not None and split != expected_split:
        raise ValueError(f"split inattendu : {split!r}; attendu {expected_split!r}.")
    frozen = dataset.get("frozen")
    if not isinstance(frozen, bool):
        raise ValueError("Le champ 'frozen' doit être un booléen.")
    if split == "test" and not frozen:
        raise ValueError("Le jeu de test final doit être marqué 'frozen': true.")

    raw_excluded_pages = dataset.get("excluded_table_pages", list(DEFAULT_EXCLUDED_TABLE_PAGES))
    if not isinstance(raw_excluded_pages, list) or any(
        isinstance(p, bool) or not isinstance(p, int) for p in raw_excluded_pages
    ):
        raise ValueError("excluded_table_pages doit être une liste d'entiers.")
    excluded_pages = set(raw_excluded_pages) | set(DEFAULT_EXCLUDED_TABLE_PAGES)

    questions = dataset.get("questions")
    if not isinstance(questions, list) or not questions:
        raise ValueError("La liste 'questions' doit être non vide.")

    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    answerable_count = 0

    for index, item in enumerate(questions):
        if not isinstance(item, dict):
            raise ValueError(f"Question {index} : objet JSON attendu.")
        qid = item.get("id")
        if not isinstance(qid, str) or not qid.strip() or qid != qid.strip():
            raise ValueError(f"Question {index} : identifiant absent ou invalide.")
        if qid in seen_ids:
            raise ValueError(f"Identifiant de question dupliqué : {qid}")
        seen_ids.add(qid)

        if item.get("split") != split:
            raise ValueError(
                f"Question {qid} : split {item.get('split')!r} incohérent avec {split!r}."
            )
        question_text = validate_query(item.get("question"))
        norm_text = _normalize_question_key(question_text)
        if norm_text in seen_texts:
            raise ValueError(f"Texte de question dupliqué dans {dataset_id} : {qid}")
        seen_texts.add(norm_text)

        answerable = item.get("answerable")
        if not isinstance(answerable, bool):
            raise ValueError(f"Question {qid} : 'answerable' doit être un booléen.")

        justification = item.get("justification")
        if not isinstance(justification, str) or not justification.strip():
            raise ValueError(f"Question {qid} : 'justification' absente ou vide.")

        expected_chunk_ids = item.get("expected_chunk_ids")
        expected_sections = item.get("expected_section_numbers")
        expected_pages = item.get("expected_pages")
        if (
            not isinstance(expected_chunk_ids, list)
            or not isinstance(expected_sections, list)
            or not isinstance(expected_pages, list)
        ):
            raise ValueError(
                f"Question {qid} : expected_chunk_ids, expected_section_numbers et "
                "expected_pages doivent être des listes."
            )

        if answerable:
            answerable_count += 1
            if not expected_chunk_ids:
                raise ValueError(
                    f"Question répondable {qid} : expected_chunk_ids ne peut pas être vide."
                )
            if len(set(expected_chunk_ids)) != len(expected_chunk_ids):
                raise ValueError(
                    f"Question {qid} : identifiants dupliqués dans expected_chunk_ids."
                )
            unknown_chunks = [cid for cid in expected_chunk_ids if cid not in chunks_by_id]
            if unknown_chunks:
                raise ValueError(
                    f"Question {qid} : chunks attendus introuvables dans le corpus : "
                    f"{unknown_chunks}"
                )

            actual_sections = sorted(
                {chunks_by_id[cid]["section_number"] for cid in expected_chunk_ids}
            )
            if sorted(set(expected_sections)) != actual_sections:
                raise ValueError(
                    f"Question {qid} : expected_section_numbers {expected_sections} "
                    f"ne correspond pas aux sections des chunks {actual_sections}."
                )

            actual_pages = sorted(
                {
                    page
                    for cid in expected_chunk_ids
                    for page in chunks_by_id[cid].get("metadata", {}).get("pages", [])
                }
            )
            if sorted(set(expected_pages)) != actual_pages:
                raise ValueError(
                    f"Question {qid} : expected_pages {expected_pages} "
                    f"ne correspond pas aux pages des chunks {actual_pages}."
                )

            forbidden_overlap = sorted(set(actual_pages) & excluded_pages)
            if forbidden_overlap:
                raise ValueError(
                    f"Question {qid} : dépend d'une page de tableau exclue "
                    f"{forbidden_overlap} (pages exclues : {sorted(excluded_pages)})."
                )
        else:
            if expected_chunk_ids or expected_sections or expected_pages:
                raise ValueError(
                    f"Question non répondable {qid} : les listes expected_* doivent être vides."
                )
            reason = item.get("abstention_reason")
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError(
                    f"Question non répondable {qid} : 'abstention_reason' requis."
                )

    if answerable_count == 0:
        raise ValueError("Le jeu d'évaluation doit contenir au moins une question répondable.")

    return dataset


def validate_disjoint_splits(
    dev_dataset: dict[str, Any], test_dataset: dict[str, Any]
) -> None:
    """Ensure development and frozen test sets share no IDs or question texts."""
    if dev_dataset.get("split") != "dev":
        raise ValueError("Le premier jeu doit avoir split='dev'.")
    if test_dataset.get("split") != "test" or not test_dataset.get("frozen"):
        raise ValueError("Le second jeu doit avoir split='test' et frozen=True.")

    dev_ids = {q["id"] for q in dev_dataset["questions"]}
    test_ids = {q["id"] for q in test_dataset["questions"]}
    shared_ids = sorted(dev_ids & test_ids)
    if shared_ids:
        raise ValueError(f"Identifiants partagés entre dev et test : {shared_ids}")

    dev_texts = {_normalize_question_key(q["question"]) for q in dev_dataset["questions"]}
    test_texts = {_normalize_question_key(q["question"]) for q in test_dataset["questions"]}
    shared_texts = sorted(dev_texts & test_texts)
    if shared_texts:
        raise ValueError(f"Questions identiques présentes dans dev et test : {shared_texts}")


def score_question_retrieval(
    question_item: dict[str, Any],
    retrieved_results: list[dict[str, Any]],
    ks: tuple[int, ...] = DEFAULT_EVAL_KS,
    top_preview_count: int = 5,
) -> dict[str, Any]:
    """Compute per-question retrieval ranks, hits@k, and reciprocal ranks."""
    validated_ks = validate_ks(ks)
    answerable = bool(question_item["answerable"])
    expected_chunk_ids = list(question_item.get("expected_chunk_ids", []))
    expected_chunk_set = set(expected_chunk_ids)
    expected_sections = list(question_item.get("expected_section_numbers", []))
    expected_section_set = set(expected_sections)

    top_preview = [
        {
            "rank": int(hit["rank"]),
            "score": round(float(hit["score"]), 6),
            "chunk_id": hit["chunk_id"],
            "section_number": hit["section_number"],
            "title": hit["title"],
            "pages": list(hit.get("pages", [])),
        }
        for hit in retrieved_results[:top_preview_count]
    ]

    record: dict[str, Any] = {
        "id": question_item["id"],
        "split": question_item["split"],
        "category": question_item.get("category", "general"),
        "question": question_item["question"],
        "answerable": answerable,
        "expected_chunk_ids": expected_chunk_ids,
        "expected_section_numbers": expected_sections,
        "expected_pages": list(question_item.get("expected_pages", [])),
    }

    if not answerable:
        record["abstention_reason"] = question_item.get("abstention_reason", "")
        record["related_section_numbers"] = list(
            question_item.get("related_section_numbers", [])
        )
        record["first_relevant_chunk_rank"] = None
        record["first_relevant_section_rank"] = None
        record["reciprocal_rank"] = None
        record["reciprocal_rank_at_10"] = None
        record["section_reciprocal_rank"] = None
        record["hit_at_k"] = None
        record["chunk_coverage_at_k"] = None
        record["section_hit_at_k"] = None
        record["top_retrieved"] = top_preview
        return record

    first_chunk_rank: int | None = None
    first_section_rank: int | None = None
    for hit in retrieved_results:
        rank = int(hit["rank"])
        if first_chunk_rank is None and hit["chunk_id"] in expected_chunk_set:
            first_chunk_rank = rank
        if first_section_rank is None and hit["section_number"] in expected_section_set:
            first_section_rank = rank
        if first_chunk_rank is not None and first_section_rank is not None:
            break

    hit_at_k: dict[str, bool] = {}
    chunk_coverage_at_k: dict[str, float] = {}
    section_hit_at_k: dict[str, bool] = {}

    for k in validated_ks:
        top_k_chunk_ids = {hit["chunk_id"] for hit in retrieved_results[:k]}
        top_k_sections = {hit["section_number"] for hit in retrieved_results[:k]}
        matched_chunks = top_k_chunk_ids & expected_chunk_set
        hit_at_k[str(k)] = bool(matched_chunks)
        chunk_coverage_at_k[str(k)] = round(
            len(matched_chunks) / len(expected_chunk_set), 6
        )
        section_hit_at_k[str(k)] = bool(top_k_sections & expected_section_set)

    rr = (1.0 / first_chunk_rank) if first_chunk_rank is not None else 0.0
    rr_at_10 = (
        (1.0 / first_chunk_rank)
        if (first_chunk_rank is not None and first_chunk_rank <= 10)
        else 0.0
    )
    section_rr = (1.0 / first_section_rank) if first_section_rank is not None else 0.0

    record["first_relevant_chunk_rank"] = first_chunk_rank
    record["first_relevant_section_rank"] = first_section_rank
    record["reciprocal_rank"] = round(rr, 6)
    record["reciprocal_rank_at_10"] = round(rr_at_10, 6)
    record["section_reciprocal_rank"] = round(section_rr, 6)
    record["hit_at_k"] = hit_at_k
    record["chunk_coverage_at_k"] = chunk_coverage_at_k
    record["section_hit_at_k"] = section_hit_at_k
    record["top_retrieved"] = top_preview
    return record


def compute_retrieval_metrics(
    question_records: list[dict[str, Any]],
    ks: tuple[int, ...] = DEFAULT_EVAL_KS,
) -> dict[str, Any]:
    """Aggregate Recall@k and MRR strictly over answerable questions."""
    validated_ks = validate_ks(ks)
    if not question_records:
        raise ValueError("Aucun résultat de question à agréger.")

    answerable_records = [r for r in question_records if r.get("answerable") is True]
    unanswerable_records = [r for r in question_records if r.get("answerable") is False]
    if not answerable_records:
        raise ValueError("Aucune question répondable dans les résultats.")

    n_ans = len(answerable_records)
    recall_at_k: dict[str, float] = {}
    hits_count_at_k: dict[str, int] = {}
    chunk_coverage_at_k: dict[str, float] = {}
    section_recall_at_k: dict[str, float] = {}

    for k in validated_ks:
        key = str(k)
        hits = sum(1 for r in answerable_records if r["hit_at_k"][key])
        hits_count_at_k[key] = hits
        recall_at_k[key] = round(hits / n_ans, 4)
        chunk_coverage_at_k[key] = round(
            sum(float(r["chunk_coverage_at_k"][key]) for r in answerable_records) / n_ans,
            4,
        )
        sec_hits = sum(1 for r in answerable_records if r["section_hit_at_k"][key])
        section_recall_at_k[key] = round(sec_hits / n_ans, 4)

    mrr = round(
        sum(float(r["reciprocal_rank"]) for r in answerable_records) / n_ans, 4
    )
    mrr_at_10 = round(
        sum(float(r["reciprocal_rank_at_10"]) for r in answerable_records) / n_ans, 4
    )
    section_mrr = round(
        sum(float(r["section_reciprocal_rank"]) for r in answerable_records) / n_ans, 4
    )
    step_pct = round(100.0 / n_ans, 2)

    return {
        "total_questions": len(question_records),
        "answerable_questions": n_ans,
        "unanswerable_questions": len(unanswerable_records),
        "ks": list(validated_ks),
        "hits_at_k": hits_count_at_k,
        "recall_at_k": recall_at_k,
        "chunk_coverage_at_k": chunk_coverage_at_k,
        "mrr": mrr,
        "mrr_at_10": mrr_at_10,
        "section_recall_at_k": section_recall_at_k,
        "section_mrr": section_mrr,
        "one_question_step_pct": step_pct,
        "statistical_note": (
            f"Sur {n_ans} questions répondables, 1 question représente {step_pct:.2f} points "
            "de Recall@k : les écarts faibles (1 à 2 questions) sont statistiquement incertains."
        ),
    }


def evaluate_dataset(
    dataset: dict[str, Any],
    chunks: list[dict[str, Any]],
    retriever_fn: Callable[[str, int], list[dict[str, Any]]],
    ks: tuple[int, ...] = DEFAULT_EVAL_KS,
    dataset_path: str | None = None,
    dataset_sha256: str | None = None,
    chunks_sha256: str | None = None,
    method_name: str = "dense_e5_small_flatip",
) -> dict[str, Any]:
    """Validate a dataset, run retrieval for each question, and return full evaluation report."""
    validated_dataset = validate_evaluation_dataset(dataset, chunks)
    validated_ks = validate_ks(ks, total_chunks=len(chunks))
    # Search across the full chunk corpus so exact rank is known even beyond max(ks).
    search_depth = len(chunks)

    question_records: list[dict[str, Any]] = []
    for item in validated_dataset["questions"]:
        retrieved = retriever_fn(item["question"], search_depth)
        scored = score_question_retrieval(
            question_item=item,
            retrieved_results=retrieved,
            ks=validated_ks,
        )
        question_records.append(scored)

    metrics = compute_retrieval_metrics(question_records, ks=validated_ks)
    return {
        "schema_version": 1,
        "evaluation_date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "method": {
            "name": method_name,
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "dimension": EMBEDDING_DIMENSION,
            "index_type": "IndexFlatIP",
        },
        "dataset": {
            "dataset_id": validated_dataset["dataset_id"],
            "split": validated_dataset["split"],
            "frozen": validated_dataset["frozen"],
            "path": dataset_path,
            "sha256": dataset_sha256,
            "chunks_sha256": chunks_sha256,
        },
        "metrics": metrics,
        "questions": question_records,
    }


def format_evaluation_summary(report: dict[str, Any]) -> str:
    """Format a human-readable summary of Recall@k, MRR, and per-question ranks."""
    ds = report["dataset"]
    m = report["metrics"]
    frozen_label = "gelé (frozen)" if ds["frozen"] else "développement (non gelé)"
    lines = [
        f"Jeu : {ds['dataset_id']} [{ds['split']} — {frozen_label}]",
        f"Questions : {m['total_questions']} au total "
        f"({m['answerable_questions']} répondables, {m['unanswerable_questions']} hors périmètre/abstention)",
        f"Méthode : {report['method']['name']} ({report['method']['model_id']})",
        "-" * 72,
    ]
    for k in m["ks"]:
        key = str(k)
        lines.append(
            f"  Recall@{k:<2} (chunk)   : {m['recall_at_k'][key]:.4f} "
            f"({m['hits_at_k'][key]}/{m['answerable_questions']}) | "
            f"couverture={m['chunk_coverage_at_k'][key]:.4f} | "
            f"Recall@{k:<2} (article)={m['section_recall_at_k'][key]:.4f}"
        )
    lines.append(
        f"  MRR (chunk)         : {m['mrr']:.4f} | "
        f"MRR@10={m['mrr_at_10']:.4f} | "
        f"MRR (article)={m['section_mrr']:.4f}"
    )
    lines.append(f"  Note : {m['statistical_note']}")
    lines.append("-" * 72)
    for q in report["questions"]:
        if q["answerable"]:
            c_rank = q["first_relevant_chunk_rank"]
            s_rank = q["first_relevant_section_rank"]
            lines.append(
                f"  {q['id']} [répondable] rang_chunk={c_rank} | rang_article={s_rank} | "
                f"attendu={q['expected_section_numbers']} ({q['expected_chunk_ids']}) | "
                f"top1={q['top_retrieved'][0]['section_number']} ({q['top_retrieved'][0]['chunk_id']})"
            )
        else:
            top1 = q["top_retrieved"][0] if q["top_retrieved"] else {"section_number": "n/a", "score": 0.0}
            lines.append(
                f"  {q['id']} [abstention] lié={q.get('related_section_numbers', [])} | "
                f"top1={top1['section_number']} (score={top1['score']:.4f})"
            )
    lines.append("=" * 72)
    return "\n".join(lines)


def save_evaluation_report(report: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
        file.write("\n")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Évaluer le retrieval dense sur le jeu de développement et/ou le jeu gelé UM8"
    )
    parser.add_argument(
        "--split",
        choices=("dev", "test", "both"),
        default="both",
        help="Jeu(x) à évaluer (défaut : both)",
    )
    parser.add_argument(
        "--dev-questions",
        default=DEFAULT_DEV_QUESTIONS_PATH,
        help="Chemin du jeu de développement JSON",
    )
    parser.add_argument(
        "--test-questions",
        default=DEFAULT_TEST_QUESTIONS_PATH,
        help="Chemin du jeu de test gelé JSON",
    )
    parser.add_argument(
        "--dev-output",
        default=DEFAULT_DEV_RESULTS_PATH,
        help="Fichier JSON de sortie pour les résultats dev",
    )
    parser.add_argument(
        "--test-output",
        default=DEFAULT_TEST_RESULTS_PATH,
        help="Fichier JSON de sortie pour les résultats test",
    )
    parser.add_argument("--chunks", default=DEFAULT_CHUNKS_PATH, help="JSON des chunks")
    parser.add_argument("--index", default=DEFAULT_INDEX_PATH, help="Fichier d'index FAISS")
    parser.add_argument(
        "--metadata", default=DEFAULT_METADATA_PATH, help="Métadonnées JSON de l'index"
    )
    parser.add_argument(
        "--ks",
        type=int,
        nargs="+",
        default=list(DEFAULT_EVAL_KS),
        help="Valeurs de k pour Recall@k (défaut : 1 3 5 10)",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    os.environ.setdefault("HF_HOME", str(project_root / ".cache" / "huggingface"))

    try:
        import faiss
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        print(
            "Dépendances manquantes. Installer requirements.txt dans l'environnement actif.",
            file=sys.stderr,
        )
        raise SystemExit(1) from error

    chunks_path = Path(args.chunks)
    try:
        chunks, index, _, vector_to_chunk_id = load_artifacts(
            chunks_path=chunks_path,
            index_path=Path(args.index),
            metadata_path=Path(args.metadata),
            faiss_module=faiss,
        )
        ks = validate_ks(args.ks, total_chunks=len(chunks))
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    dev_path = Path(args.dev_questions)
    test_path = Path(args.test_questions)
    datasets_to_run: list[tuple[dict[str, Any], Path, Path]] = []

    try:
        dev_data = None
        test_data = None
        if args.split in {"dev", "both"} or test_path.is_file():
            if args.split in {"dev", "both"} and not dev_path.is_file():
                raise FileNotFoundError(f"Jeu de développement introuvable : {dev_path}")
            if dev_path.is_file():
                with dev_path.open("r", encoding="utf-8") as file:
                    dev_data = validate_evaluation_dataset(
                        json.load(file), chunks, expected_split="dev"
                    )
        if args.split in {"test", "both"} or dev_path.is_file():
            if args.split in {"test", "both"} and not test_path.is_file():
                raise FileNotFoundError(f"Jeu de test introuvable : {test_path}")
            if test_path.is_file():
                with test_path.open("r", encoding="utf-8") as file:
                    test_data = validate_evaluation_dataset(
                        json.load(file), chunks, expected_split="test"
                    )
        if dev_data is not None and test_data is not None:
            validate_disjoint_splits(dev_data, test_data)

        if args.split in {"dev", "both"} and dev_data is not None:
            datasets_to_run.append((dev_data, dev_path, Path(args.dev_output)))
        if args.split in {"test", "both"} and test_data is not None:
            datasets_to_run.append((test_data, test_path, Path(args.test_output)))
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    model = load_embedding_model(SentenceTransformer)
    chunks_sha = sha256_file(chunks_path)

    def dense_retriever(question: str, top_k: int) -> list[dict[str, Any]]:
        payload = retrieve_for_query(
            query=question,
            model=model,
            index=index,
            chunks=chunks,
            vector_to_chunk_id=vector_to_chunk_id,
            top_k=top_k,
            tokenizer=model[0].tokenizer,
            max_sequence_tokens=MAX_SEQUENCE_TOKENS,
            expected_dimension=EMBEDDING_DIMENSION,
        )
        return payload["results"]

    for ds, ds_path, out_path in datasets_to_run:
        report = evaluate_dataset(
            dataset=ds,
            chunks=chunks,
            retriever_fn=dense_retriever,
            ks=ks,
            dataset_path=str(ds_path).replace("\\", "/"),
            dataset_sha256=sha256_file(ds_path),
            chunks_sha256=chunks_sha,
        )
        save_evaluation_report(report, out_path)
        print(format_evaluation_summary(report))
        print(f"Résultats sauvegardés : {out_path}\n")


if __name__ == "__main__":
    main()
