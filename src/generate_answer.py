#!/usr/bin/env python3

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from citation_validator import (
    classify_scope_abstention,
    detect_abstention,
    extract_citations,
    validate_citations_against_context,
)
from embedding_config import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_INDEX_PATH,
    DEFAULT_METADATA_PATH,
    DEFAULT_TOP_K,
)
from hybrid_retrieval import HybridRetriever
from llm_client import BaseLLMClient, get_llm_client
from prompt_template import SYSTEM_PROMPT, build_user_prompt
from retrieve import load_artifacts, load_embedding_model, validate_query

# these pages contain tables with unreliable extracted cell structure
UNVALIDATED_TABLE_PAGES = frozenset({322, 324})


def _sources_summary(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # returns compact source metadata for the final result
    return [
        {
            "rank": chunk["rank"],
            "id": chunk["id"],
            "section_number": chunk["section_number"],
            "title": chunk["title"],
            "pages": list(chunk.get("pages", [])),
        }
        for chunk in chunks
    ]


def _scope_abstention(
    question: str, reason: str, sources: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    # stops known out-of-scope requests before retrieval and generation
    answer = (
        "[ABSTENTION] Cette demande nécessite un document absent du corpus ou "
        "une vérification parcellaire. Le prototype couvre uniquement le règlement écrit UM8."
    )
    return {
        "question": question,
        "status": "abstained",
        "answer": answer,
        "raw_answer": None,
        "abstained": True,
        "abstention_reason": reason,
        "citations": validate_citations_against_context([], []),
        "retrieved_sources": _sources_summary(sources or []),
        "model": "application-scope-guard",
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def filter_generation_context(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # removes chunks that include unvalidated table pages
    return [
        chunk
        for chunk in chunks
        if not (set(chunk.get("pages", [])) & UNVALIDATED_TABLE_PAGES)
    ]


def answer_question(
    question: str,
    retriever: HybridRetriever,
    llm_client: BaseLLMClient,
    top_k: int = DEFAULT_TOP_K,
    mode: str = "hybrid",
) -> dict[str, Any]:
    # retrieves sources, calls the model, then fails closed on bad citations
    cleaned_question = validate_query(question)
    scope_reason = classify_scope_abstention(cleaned_question)
    if scope_reason:
        return _scope_abstention(cleaned_question, scope_reason)

    corpus = getattr(retriever, "chunks", [])
    candidate_k = top_k
    if isinstance(corpus, list) and corpus:
        candidate_k = min(max(top_k * 2, top_k), len(corpus))
    retrieved_chunks = filter_generation_context(
        retriever.retrieve(query=cleaned_question, top_k=candidate_k, mode=mode)
    )[:top_k]
    if not retrieved_chunks:
        return _scope_abstention(
            cleaned_question, "tableau_non_valide", sources=[]
        )
    response = llm_client.generate(
        prompt=build_user_prompt(cleaned_question, retrieved_chunks),
        system_prompt=SYSTEM_PROMPT,
    )
    raw_answer = response.text.strip()
    abstained, abstention_reason = detect_abstention(raw_answer)
    citations = validate_citations_against_context(
        extract_citations(raw_answer), retrieved_chunks
    )

    status = "answered"
    answer = raw_answer
    if abstained:
        status = "abstained"
    elif not citations["all_verified"]:
        status = "rejected"
        abstained = True
        abstention_reason = "citation_invalide"
        answer = (
            "[ABSTENTION] Je ne peux pas fournir cette réponse : ses citations "
            "ne correspondent pas entièrement aux extraits récupérés."
        )

    return {
        "question": cleaned_question,
        "status": status,
        "answer": answer,
        "raw_answer": raw_answer,
        "abstained": abstained,
        "abstention_reason": abstention_reason,
        "citations": citations,
        "retrieved_sources": _sources_summary(retrieved_chunks),
        "model": response.model,
        "usage": {
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
            "total_tokens": response.total_tokens,
        },
    }


def format_answer_report(payload: dict[str, Any]) -> str:
    lines = [
        "=" * 70,
        f"Question : {payload['question']}",
        f"Statut : {payload['status']}",
        f"Modèle : {payload['model']}",
        "-" * 70,
        "Réponse :",
        payload["answer"],
        "-" * 70,
        (
            f"Citations : {payload['citations']['verified_count']}/"
            f"{payload['citations']['total_citations']} vérifiées"
        ),
    ]
    if payload["citations"]["unverified_citations"]:
        lines.append("Citations refusées :")
        for item in payload["citations"]["unverified_citations"]:
            lines.append(f"  - {item['citation']} : {item['error']}")
    if payload["retrieved_sources"]:
        lines.extend(("-" * 70, "Sources fournies au modèle :"))
        for source in payload["retrieved_sources"]:
            pages = ", ".join(str(page) for page in source["pages"])
            lines.append(
                f"  [{source['rank']}] Art. {source['section_number']} — "
                f"{source['title']} (p. {pages})"
            )
    lines.append("=" * 70)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Réponse RAG UM8 avec citations vérifiées.")
    parser.add_argument("question", help="Question en langage naturel.")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--mode", choices=["hybrid", "dense", "bm25"], default="hybrid")
    parser.add_argument("--mock", action="store_true", help="Utiliser le client hors ligne.")
    parser.add_argument("--chunks", default=DEFAULT_CHUNKS_PATH)
    parser.add_argument("--index", default=DEFAULT_INDEX_PATH)
    parser.add_argument("--metadata", default=DEFAULT_METADATA_PATH)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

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
    retriever = HybridRetriever(
        chunks=chunks,
        index=index,
        vector_to_id=vector_to_id,
        embedding_model=load_embedding_model(SentenceTransformer),
    )
    result = answer_question(
        question=args.question,
        retriever=retriever,
        llm_client=get_llm_client(force_mock=args.mock),
        top_k=args.top_k,
        mode=args.mode,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False) if args.json else format_answer_report(result))


if __name__ == "__main__":
    main()
