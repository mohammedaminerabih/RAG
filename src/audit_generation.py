#!/usr/bin/env python3
# audit de fidelite des reponses generees (phase 9)
# 1. lance le pipeline complet (recherche + llm) sur un jeu d'evaluation
# 2. calcule les mesures automatiques (statuts, citations, abstentions)
# 3. ecrit une grille de relecture humaine : correcte / partielle / fausse
# le prompt se regle sur le jeu dev ; le jeu test gele ne sert qu'a la mesure finale.

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from build_index import sha256_file
from citation_validator import extract_citations
from embedding_config import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_DEV_QUESTIONS_PATH,
    DEFAULT_TEST_QUESTIONS_PATH,
    DEFAULT_TOP_K,
)
from generate_answer import answer_question
from prompt_template import PROMPT_VERSION, SYSTEM_PROMPT

GRADES = ("correcte", "partielle", "fausse")
DATASET_PATHS = {"dev": DEFAULT_DEV_QUESTIONS_PATH, "test": DEFAULT_TEST_QUESTIONS_PATH}


def output_paths(
    split: str, version: str = PROMPT_VERSION, results_dir: Path = Path("results")
) -> dict[str, Path]:
    # un jeu de fichiers par version du prompt, pour comparer avant / apres
    return {
        "audit": results_dir / f"um8_{split}_generation_audit_{version}.json",
        "review": results_dir / f"um8_{split}_review_{version}.md",
        "grades": results_dir / f"um8_{split}_grades_{version}.csv",
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    # json lisible, termine par un saut de ligne comme les autres fichiers du projet
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def audit_question(item: dict[str, Any], retriever: Any, llm_client: Any) -> dict[str, Any]:
    # fait tourner une question et garde tout ce qu'il faut pour la juger
    start = time.perf_counter()
    result = answer_question(item["question"], retriever, llm_client, top_k=DEFAULT_TOP_K)
    latency = time.perf_counter() - start

    cited_sections = sorted(
        {c["article"] for c in extract_citations(result["raw_answer"] or "") if c.get("article")}
    )
    retrieved_ids = [source["id"] for source in result["retrieved_sources"]]
    expected_ids = item.get("expected_chunk_ids", [])
    expected_sections = item.get("expected_section_numbers", [])
    return {
        "id": item["id"],
        "category": item["category"],
        "answerable": bool(item["answerable"]),
        "question": item["question"],
        "reference": item.get("justification", ""),
        "status": result["status"],
        "answer": result["answer"],
        "raw_answer": result["raw_answer"],
        "abstention_reason": result["abstention_reason"],
        "citations_verified": result["citations"]["verified_count"],
        "citations_total": result["citations"]["total_citations"],
        "cited_sections": cited_sections,
        "expected_sections": expected_sections,
        "expected_chunk_ids": expected_ids,
        "retrieved_chunk_ids": retrieved_ids,
        "expected_in_context": any(chunk_id in retrieved_ids for chunk_id in expected_ids),
        "cites_expected_section": bool(set(cited_sections) & set(expected_sections)),
        "model": result["model"],
        "latency_s": round(latency, 2),
        "usage": result["usage"],
    }


def _rate(count: int, total: int) -> float:
    return round(count / total, 4) if total else 0.0


def summarize_audit(records: list[dict[str, Any]]) -> dict[str, Any]:
    # mesures automatiques ; elles ne disent pas si une reponse est complete
    answerable = [r for r in records if r["answerable"]]
    unanswerable = [r for r in records if not r["answerable"]]

    def count(rows: list[dict[str, Any]], status: str) -> int:
        return sum(1 for r in rows if r["status"] == status)

    answered = [r for r in answerable if r["status"] == "answered"]
    with_citations = [r for r in records if r["citations_total"] > 0]
    verified = sum(r["citations_verified"] for r in with_citations)
    total_citations = sum(r["citations_total"] for r in with_citations)
    return {
        "answerable": {
            "total": len(answerable),
            "answered": count(answerable, "answered"),
            "abstained": count(answerable, "abstained"),
            "rejected": count(answerable, "rejected"),
            "answered_rate": _rate(len(answered), len(answerable)),
            # plafond fixe par la recherche : le bon passage etait-il donne au modele ?
            "expected_in_context_rate": _rate(
                sum(r["expected_in_context"] for r in answerable), len(answerable)
            ),
            "cites_expected_section_rate": _rate(
                sum(r["cites_expected_section"] for r in answered), len(answered)
            ),
        },
        "unanswerable": {
            "total": len(unanswerable),
            "abstained": count(unanswerable, "abstained"),
            "rejected": count(unanswerable, "rejected"),
            "answered": count(unanswerable, "answered"),
            "correct_refusal_rate": _rate(
                len(unanswerable) - count(unanswerable, "answered"), len(unanswerable)
            ),
        },
        "citations": {
            "verified": verified,
            "total": total_citations,
            "precision": _rate(verified, total_citations),
        },
        "mean_latency_s": round(sum(r["latency_s"] for r in records) / len(records), 2)
        if records
        else 0.0,
    }


def build_review_markdown(records: list[dict[str, Any]], chunks_by_id: dict[str, Any]) -> str:
    # grille de lecture : question, reponse, reponse attendue et texte source cote a cote
    lines = [
        "# Grille de relecture des réponses",
        "",
        "Pour chaque réponse marquée « à noter », comparer la réponse au texte source, puis remplir la",
        "colonne `grade` du fichier CSV : `correcte`, `partielle` (juste mais incomplète) ou `fausse`.",
        "",
    ]
    for r in records:
        to_grade = r["answerable"] and r["status"] == "answered"
        lines += [
            f"## {r['id']} — {r['category']}" + (" — à noter" if to_grade else ""),
            "",
            f"**Question :** {r['question']}",
            "",
            f"**Statut :** {r['status']}"
            + (f" ({r['abstention_reason']})" if r["abstention_reason"] else "")
            + f" — citations vérifiées : {r['citations_verified']}/{r['citations_total']}",
            "",
            f"**Réponse du système :** {r['answer']}",
            "",
            f"**Réponse attendue (justification du jeu) :** {r['reference']}",
            "",
        ]
        for chunk_id in r["expected_chunk_ids"]:
            chunk = chunks_by_id.get(chunk_id)
            if chunk:
                # format du fichier de chunks : texte dans content, pages dans metadata
                pages = ", ".join(str(p) for p in chunk.get("metadata", {}).get("pages", []))
                lines += [
                    f"**Texte source — Art. {chunk['section_number']} (p. {pages}) :**",
                    "",
                    "> " + chunk["content"].replace("\n", "\n> "),
                    "",
                ]
        lines += ["---", ""]
    return "\n".join(lines)


def write_grades_template(records: list[dict[str, Any]], path: Path) -> int:
    # seules les reponses affichees a l'utilisateur pour une question repondable sont notees
    rows = [r for r in records if r["answerable"] and r["status"] == "answered"]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "grade", "comment"])
        for r in rows:
            writer.writerow([r["id"], "", ""])
    return len(rows)


def score_grades(path: Path) -> dict[str, Any]:
    # lit la grille remplie a la main et calcule les taux
    with path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    grades = [row["grade"].strip().casefold() for row in rows]
    missing = [row["id"] for row, grade in zip(rows, grades, strict=True) if not grade]
    invalid = [
        row["id"] for row, grade in zip(rows, grades, strict=True) if grade and grade not in GRADES
    ]
    if missing or invalid:
        raise ValueError(f"notes manquantes : {missing} ; notes invalides : {invalid}")
    total = len(grades)
    return {
        "graded": total,
        **{grade: grades.count(grade) for grade in GRADES},
        **{f"{grade}_rate": _rate(grades.count(grade), total) for grade in GRADES},
    }


def format_summary(summary: dict[str, Any]) -> str:
    a, u, c = summary["answerable"], summary["unanswerable"], summary["citations"]
    return "\n".join(
        [
            f"Questions répondables : {a['total']}",
            f"  répondues {a['answered']} | abstentions {a['abstained']} | rejetées {a['rejected']}",
            f"  bon passage fourni au modèle : {a['expected_in_context_rate']:.0%}",
            f"  réponses qui citent l'article attendu : {a['cites_expected_section_rate']:.0%}",
            f"Questions hors périmètre : {u['total']}",
            f"  refus corrects : {u['total'] - u['answered']}/{u['total']}"
            f" (abstentions {u['abstained']}, rejets {u['rejected']})",
            f"Citations vérifiées : {c['verified']}/{c['total']} ({c['precision']:.0%})",
            f"Latence moyenne : {summary['mean_latency_s']} s",
        ]
    )


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Audit de fidélité des réponses RAG UM8.")
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--score", action="store_true", help="Noter la grille CSV déjà remplie.")
    parser.add_argument("--allow-mock", action="store_true", help="Autoriser le LLM simulé.")
    parser.add_argument("--force", action="store_true", help="Écraser une grille déjà notée.")
    parser.add_argument(
        "--label",
        default=PROMPT_VERSION,
        help="Nom de la configuration testée (ex. v2-reasoning) ; par défaut la version du prompt.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    os.chdir(project_root)
    if not args.label.startswith(PROMPT_VERSION) and not args.score:
        parser.error(f"le label doit commencer par la version du prompt actuel ({PROMPT_VERSION}).")
    paths = output_paths(args.split, args.label)

    if args.score:
        scores = score_grades(paths["grades"])
        audit = json.loads(paths["audit"].read_text(encoding="utf-8"))
        audit["manual_review"] = scores
        write_json(paths["audit"], audit)
        print(json.dumps(scores, indent=2, ensure_ascii=False))
        return

    if paths["grades"].is_file() and not args.force:
        with paths["grades"].open(encoding="utf-8") as file:
            if any(row["grade"].strip() for row in csv.DictReader(file)):
                parser.error(f"{paths['grades']} contient déjà des notes : utiliser --force.")

    os.environ.setdefault("HF_HOME", str(project_root / ".cache" / "huggingface"))
    from api import build_retriever
    from llm_client import MockLLMClient, get_llm_client

    llm_client = get_llm_client()
    if isinstance(llm_client, MockLLMClient) and not args.allow_mock:
        parser.error("LLM simulé actif : configurer un vrai LLM dans .env ou passer --allow-mock.")

    dataset_path = Path(DATASET_PATHS[args.split])
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    retriever = build_retriever()

    records = []
    for item in dataset["questions"]:
        record = audit_question(item, retriever, llm_client)
        records.append(record)
        print(f"{record['id']} {record['status']:<9} {record['latency_s']:>6.1f} s")

    summary = summarize_audit(records)
    audit = {
        "schema_version": 1,
        "split": args.split,
        "dataset_sha256": sha256_file(dataset_path),
        "chunks_sha256": sha256_file(Path(DEFAULT_CHUNKS_PATH)),
        "llm": {
            "model": getattr(llm_client, "model", type(llm_client).__name__),
            "max_tokens": getattr(llm_client, "max_tokens", None),
            "temperature": getattr(llm_client, "temperature", None),
            "reasoning_effort": getattr(llm_client, "reasoning_effort", None),
        },
        "top_k": DEFAULT_TOP_K,
        "label": args.label,
        "prompt_version": PROMPT_VERSION,
        "system_prompt": SYSTEM_PROMPT,
        "summary": summary,
        "questions": records,
    }
    paths["audit"].parent.mkdir(parents=True, exist_ok=True)
    write_json(paths["audit"], audit)
    chunks_by_id = {c["id"]: c for c in retriever.chunks}
    paths["review"].write_text(build_review_markdown(records, chunks_by_id), encoding="utf-8")
    to_grade = write_grades_template(records, paths["grades"])

    print()
    print(format_summary(summary))
    print(f"\nRésultats : {paths['audit']}")
    print(f"Relecture : {paths['review']} ({to_grade} réponses à noter dans {paths['grades']})")


if __name__ == "__main__":
    main()
