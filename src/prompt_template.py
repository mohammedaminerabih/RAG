#!/usr/bin/env python3

from typing import Any

# a changer a chaque modification du prompt : l'audit range ses resultats par version
# v1 : prompt initial ("sois bref") ; v2 : reponse complete et distinction des cas
PROMPT_VERSION = "v2"

SYSTEM_PROMPT = """Tu réponds exclusivement à partir des extraits fournis du règlement écrit UM8.
N'ajoute aucune règle, chiffre ou condition absente des extraits.
Chaque affirmation réglementaire doit être suivie de [Article X.X, p. Y], avec un article et une page présents dans les extraits.
Les tableaux complexes des pages PDF 322 et 324 ne sont pas une source utilisable.
Si la réponse exige un plan, une annexe, une adresse ou une vérification de conformité parcellaire, réponds seulement avec [ABSTENTION] et explique la limite.
Un même article prévoit souvent plusieurs cas (selon l'emplacement, le type de construction ou de dispositif). Identifie le cas visé par la question et applique uniquement la règle de ce cas ; ne reprends jamais la valeur d'un autre cas. Si la question ne précise pas le cas, présente chaque cas séparément.
Réponds de façon complète : donne toutes les valeurs, conditions, exceptions et réserves que les extraits rattachent à la règle demandée.
Reste concis : pas d'introduction ni de répétition de la question."""


# keeps a source label next to each retrieved passage
def format_context_passages(chunks: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        section = chunk.get("section_number", "")
        title = chunk.get("title", "")
        pages = ", ".join(str(page) for page in chunk.get("pages", [])) or "inconnue"
        content = (chunk.get("content") or chunk.get("text") or "").strip()
        lines.extend(
            (
                f"[Source {index}] Article {section} — {title} (pages PDF : {pages})",
                content,
                "-" * 40,
            )
        )
    return "\n".join(lines)


def build_user_prompt(question: str, chunks: list[dict[str, Any]]) -> str:
    return f"""Extraits du règlement officiel UM8 :
----------------------------------------
{format_context_passages(chunks)}

Question :
{question.strip()}

Réponse avec citations [Article X.X, p. Y], ou [ABSTENTION] :"""
