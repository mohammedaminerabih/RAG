#!/usr/bin/env python3

import re
from typing import Any

# formats acceptes : [Article 1.2, p. 305], [Article 1.2, p. 305-306], [Article 1.2, p. 305, 306]
# et la meme chose entre parentheses ; la verification des pages reste stricte
CITATION_RE = re.compile(
    r"(?:\[|\()(?:article\s+(?P<article>\d+(?:\.\d+)*))?"
    r"(?:,\s*(?:p(?:ages?)?\.?\s*)?"
    r"(?P<pages>\d+(?:\s*(?:-|à|,|et)\s*\d+)*))?(?:\]|\))",
    re.IGNORECASE,
)
SOURCE_REF_RE = re.compile(r"\[source\s+(\d+)\]", re.IGNORECASE)
ARTICLE_MENTION_RE = re.compile(r"\barticle\s+(\d+(?:\.\d+)*)\b", re.IGNORECASE)

ABSTENTION_MARKERS = {
    "[abstention]": "balise_explicite",
    "plan de zonage": "dependance_cartographique",
    "document graphique": "dependance_cartographique",
    "planche graphique": "dependance_cartographique",
    "plan d'alignement": "dependance_cartographique",
    "marge graphique": "dependance_cartographique",
    "ppri": "annexe_absente",
    "inondation": "annexe_absente",
    "peb": "annexe_absente",
    "plan d'exposition au bruit": "annexe_absente",
    "ne permet pas de répondre": "contexte_insuffisant",
    "ne peut pas être déterminé": "contexte_insuffisant",
    "information absente": "contexte_insuffisant",
    "non précisé dans le règlement écrit": "contexte_insuffisant",
}


def _citation_pages(raw_pages: str | None) -> list[int] | None:
    # expands a cited page range into individual pages
    if raw_pages is None:
        return None
    pages: list[int] = []
    # une liste "305, 306" ou "305 et 306", dont chaque element peut etre une plage "305-307"
    for item in re.split(r"\s*(?:,|\bet\b)\s*", raw_pages):
        parts = re.split(r"\s*(?:-|à)\s*", item)
        try:
            values = [int(part) for part in parts]
        except ValueError:
            return []
        if len(values) == 2:
            if values[0] > values[1]:
                return []
            pages.extend(range(values[0], values[1] + 1))
        elif len(values) == 1:
            pages.append(values[0])
        else:
            return []
    return pages


def extract_citations(text: str) -> list[dict[str, Any]]:
    # reads article and page references from a model answer
    if not isinstance(text, str):
        return []

    citations: list[dict[str, Any]] = []
    for match in CITATION_RE.finditer(text):
        article = match.group("article")
        raw_pages = match.group("pages")
        if article or raw_pages:
            citations.append(
                {
                    "raw": match.group(0),
                    "type": "article_page",
                    "article": article,
                    "page": raw_pages,
                    "pages": _citation_pages(raw_pages),
                }
            )

    for match in SOURCE_REF_RE.finditer(text):
        citations.append(
            {
                "raw": match.group(0),
                "type": "source_index",
                "source_idx": int(match.group(1)),
            }
        )

    if not citations:
        for match in ARTICLE_MENTION_RE.finditer(text):
            citations.append(
                {
                    "raw": match.group(0),
                    "type": "article_mention",
                    "article": match.group(1),
                    "page": None,
                    "pages": None,
                }
            )
    return citations


def validate_citations_against_context(
    citations: list[dict[str, Any]],
    retrieved_chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    # accepts only citations supported by retrieved chunks
    chunks_by_section: dict[str, list[dict[str, Any]]] = {}
    for index, chunk in enumerate(retrieved_chunks, start=1):
        section = str(chunk.get("section_number", ""))
        chunks_by_section.setdefault(section, []).append({"chunk": chunk, "source_idx": index})

    verified: list[dict[str, Any]] = []
    unverified: list[dict[str, Any]] = []
    for citation in citations:
        valid = False
        matched_chunk_id = None
        error = None
        citation_type = citation["type"]

        if citation_type == "source_index":
            source_index = citation["source_idx"]
            if 1 <= source_index <= len(retrieved_chunks):
                valid = True
                matched_chunk_id = retrieved_chunks[source_index - 1]["id"]
            else:
                error = f"indice Source {source_index} hors de portée"
        elif citation_type == "article_page":
            article = citation.get("article")
            pages = citation.get("pages", _citation_pages(citation.get("page")))
            if not article:
                error = "article absent de la citation"
            elif not pages:
                error = "numéro de page absent ou invalide"
            elif article not in chunks_by_section:
                error = f"article {article} absent du contexte récupéré"
            else:
                candidates = chunks_by_section[article]
                context_pages = {
                    page for item in candidates for page in item["chunk"].get("pages", [])
                }
                if set(pages).issubset(context_pages):
                    valid = True
                    for item in candidates:
                        if set(pages) & set(item["chunk"].get("pages", [])):
                            matched_chunk_id = item["chunk"]["id"]
                            break
                else:
                    error = (
                        f"page(s) {citation.get('page')} absente(s) des pages de "
                        f"l'article {article} dans le contexte"
                    )
        else:
            error = "citation sans page : utiliser [Article X.X, p. Y]"

        record = {
            "citation": citation["raw"],
            "verified": valid,
            "matched_chunk_id": matched_chunk_id,
            "error": error,
        }
        (verified if valid else unverified).append(record)

    total = len(citations)
    precision = len(verified) / total if total else 0.0
    return {
        "total_citations": total,
        "verified_count": len(verified),
        "unverified_count": len(unverified),
        "precision": round(precision, 4),
        "all_verified": total > 0 and not unverified,
        "verified_citations": verified,
        "unverified_citations": unverified,
    }


# themes qui signalent un document absent ; une reponse qui cite un article peut
# legitimement les mentionner (ex. "sauf hauteur fixee au plan de zonage")
TOPIC_ABSTENTION_REASONS = frozenset({"dependance_cartographique", "annexe_absente"})


def detect_abstention(text: str) -> tuple[bool, str | None]:
    if not isinstance(text, str):
        return False, None
    normalized = text.casefold()
    cites_article = any(c["type"] == "article_page" for c in extract_citations(text))
    for marker, reason in ABSTENTION_MARKERS.items():
        if marker not in normalized:
            continue
        if reason in TOPIC_ABSTENTION_REASONS and cites_article:
            continue
        return True, reason
    return False, None


def classify_scope_abstention(question: str) -> str | None:
    # blocks questions outside the written regulation corpus
    normalized = question.casefold()
    if any(
        marker in normalized
        for marker in (
            "plan de zonage",
            "plan d'alignement",
            "marge graphique",
            "ppri",
            "plan d'exposition au bruit",
            "peb",
            "servitude",
        )
    ):
        return "document_absent_du_corpus"
    personal_markers = ("mon terrain", "ma parcelle", "mon adresse", "mon projet")
    location_markers = (" adresse ", " parcelle ", " terrain situé", " terrain situe")
    if any(marker in normalized for marker in personal_markers + location_markers):
        return "verification_parcellaire_hors_perimetre"
    return None
