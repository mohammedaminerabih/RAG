#!/usr/bin/env python3
# tests unitaires pour le client llm, le prompt et la validation des citations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from citation_validator import (
    classify_scope_abstention,
    detect_abstention,
    extract_citations,
    validate_citations_against_context,
)
from generate_answer import answer_question, filter_generation_context
from llm_client import MockLLMClient, load_dotenv_if_present
from prompt_template import build_user_prompt, format_context_passages


def test_mock_llm_client_returns_deterministic_response() -> None:
    # verifie que le faux client repond sans appel reseau
    client = MockLLMClient(default_response="Reponse par defaut [Article 1.1, p. 303].")
    resp = client.generate("Question test ?")
    assert resp.text == "Reponse par defaut [Article 1.1, p. 303]."
    assert resp.model == "mock-deterministic"
    assert len(client.call_history) == 1
    assert "Question test ?" in client.call_history[0]["prompt"]


def test_mock_llm_client_mapped_responses() -> None:
    # verifie le mapping specifique par mot-cle
    client = MockLLMClient()
    client.set_response_for_query(
        "stationnement velo", "Le velo a moins de 100m [Article 1.4.2.1, p. 320]."
    )
    resp = client.generate("Quelles sont les regles de stationnement velo ?")
    assert "100m" in resp.text
    assert "[Article 1.4.2.1, p. 320]" in resp.text


def test_default_mock_cites_first_context_source() -> None:
    response = MockLLMClient().generate(
        "[Source 1] Article 2.4.2 — Clôtures (pages PDF : 331)\nTexte"
    )
    assert "[Article 2.4.2, p. 331]" in response.text


def test_prompt_template_formats_context_and_pages() -> None:
    # verifie le formatage du contexte
    chunks = [
        {
            "id": "c1",
            "section_number": "1.3.2.1",
            "title": "Implantation voies",
            "pages": [315, 316],
            "content": "Retrait minimal de 3 metres.",
        }
    ]
    formatted = format_context_passages(chunks)
    assert "[Source 1]" in formatted
    assert "Article 1.3.2.1 — Implantation voies" in formatted
    assert "pages PDF : 315, 316" in formatted
    assert "Retrait minimal de 3 metres." in formatted

    user_prompt = build_user_prompt("Quelle distance ?", chunks)
    assert "Question :" in user_prompt
    assert "Quelle distance ?" in user_prompt


def test_citation_extraction_formats() -> None:
    # verifie l'extraction des differents types de citations
    text = "Règle un [Article 1.3.2.1, p. 315] et règle deux [Article 2.1, pages 320-321] et [Source 1]."
    citations = extract_citations(text)
    assert len(citations) == 3
    assert citations[0]["article"] == "1.3.2.1"
    assert citations[0]["page"] == "315"
    assert citations[1]["article"] == "2.1"
    assert citations[2]["type"] == "source_index"
    assert citations[2]["source_idx"] == 1


def test_citation_validation_against_context_valid() -> None:
    # verifie la validation d'une citation conforme aux extraits
    chunks = [
        {
            "id": "chunk_101",
            "section_number": "1.3.2.1",
            "title": "Implantation",
            "pages": [315, 316],
        }
    ]
    citations = [
        {
            "raw": "[Article 1.3.2.1, p. 315]",
            "type": "article_page",
            "article": "1.3.2.1",
            "page": "315",
        },
        {"raw": "[Source 1]", "type": "source_index", "source_idx": 1},
    ]
    report = validate_citations_against_context(citations, chunks)
    assert report["total_citations"] == 2
    assert report["verified_count"] == 2
    assert report["unverified_count"] == 0
    assert report["precision"] == 1.0
    assert report["verified_citations"][0]["matched_chunk_id"] == "chunk_101"


def test_citation_validation_detects_hallucinated_article_or_page() -> None:
    # verifie le rejet d'une citation inventee
    chunks = [
        {
            "id": "chunk_101",
            "section_number": "1.1",
            "title": "Generalites",
            "pages": [303],
        }
    ]
    citations = [
        {"raw": "[Article 9.9, p. 303]", "type": "article_page", "article": "9.9", "page": "303"},
        {"raw": "[Article 1.1, p. 999]", "type": "article_page", "article": "1.1", "page": "999"},
        {"raw": "[Source 5]", "type": "source_index", "source_idx": 5},
    ]
    report = validate_citations_against_context(citations, chunks)
    assert report["total_citations"] == 3
    assert report["verified_count"] == 0
    assert report["unverified_count"] == 3
    assert report["precision"] == 0.0


def test_abstention_detection_markers() -> None:
    # verifie la detection d'abstention
    # 1. balise explicite
    is_abs, reason = detect_abstention("[ABSTENTION] Cette règle n'est pas applicable.")
    assert is_abs is True
    assert reason == "balise_explicite"

    # 2. dependance cartographique
    is_abs, reason = detect_abstention("La règle dépend du plan de zonage au 1/2000 non fourni.")
    assert is_abs is True
    assert reason == "dependance_cartographique"

    # 3. annexe absente
    is_abs, reason = detect_abstention("Il faut consulter l'annexe du PPRI pour cette zone.")
    assert is_abs is True
    assert reason == "annexe_absente"

    # 4. reponse normale
    is_abs, reason = detect_abstention("La hauteur maximale autorisée est de 10 mètres.")
    assert is_abs is False
    assert reason is None


def test_cited_answer_mentioning_zoning_plan_is_not_an_abstention() -> None:
    # regression dev-06 : l'exception d'une regle cite le plan de zonage
    answer = (
        "La hauteur ne peut excéder 12 m, sauf hauteur supérieure fixée au présent "
        "règlement ou au plan de zonage [Article 2.3.3, p. 326]."
    )
    assert detect_abstention(answer) == (False, None)


def test_explicit_tag_wins_even_with_citation() -> None:
    answer = "[ABSTENTION] Le plan de zonage est nécessaire [Article 2.3.3, p. 326]."
    assert detect_abstention(answer) == (True, "balise_explicite")


def test_end_to_end_answer_question_with_mock_retriever() -> None:
    # test du pipeline de bout en bout avec faux retriever et faux llm
    class FakeRetriever:
        def retrieve(self, query: str, top_k: int = 5, mode: str = "hybrid"):
            return [
                {
                    "rank": 1,
                    "id": "UM8-1.3.2.1-01",
                    "section_number": "1.3.2.1",
                    "title": "Implantation par rapport aux voies",
                    "pages": [315],
                    "content": "Le retrait minimal est de 3 mètres.",
                }
            ]

    llm = MockLLMClient(default_response="Le retrait minimal est de 3m [Article 1.3.2.1, p. 315].")
    res = answer_question("Quel retrait ?", FakeRetriever(), llm, top_k=1)

    assert res["abstained"] is False
    assert res["citations"]["verified_count"] == 1
    assert res["citations"]["precision"] == 1.0
    assert len(res["retrieved_sources"]) == 1
    assert res["retrieved_sources"][0]["section_number"] == "1.3.2.1"


def test_citation_without_page_is_not_grounded() -> None:
    chunks = [{"id": "c1", "section_number": "1.1", "pages": [303]}]
    citations = extract_citations("Texte [Article 1.1].")
    report = validate_citations_against_context(citations, chunks)
    assert report["all_verified"] is False
    assert report["unverified_citations"][0]["error"] == "numéro de page absent ou invalide"


def test_citation_page_range_must_match_context() -> None:
    chunks = [{"id": "c1", "section_number": "1.2", "pages": [305, 306]}]
    citations = extract_citations("Texte [Article 1.2, pages 305-306].")
    report = validate_citations_against_context(citations, chunks)
    assert report["all_verified"] is True


def test_invalid_model_citation_is_rejected() -> None:
    class FakeRetriever:
        def retrieve(self, query: str, top_k: int = 5, mode: str = "hybrid"):
            return [
                {
                    "rank": 1,
                    "id": "c1",
                    "section_number": "1.1",
                    "title": "Titre",
                    "pages": [303],
                    "content": "Texte source.",
                }
            ]

    result = answer_question(
        "Question valide ?",
        FakeRetriever(),
        MockLLMClient("Réponse non sourcée [Article 9.9, p. 999]."),
    )
    assert result["status"] == "rejected"
    assert result["abstention_reason"] == "citation_invalide"
    assert "[ABSTENTION]" in result["answer"]
    assert "Article 9.9" in result["raw_answer"]


def test_scope_guard_skips_retrieval_and_llm() -> None:
    class FailingRetriever:
        def retrieve(self, *args, **kwargs):
            raise AssertionError("le retrieval ne doit pas être appelé")

    client = MockLLMClient()
    result = answer_question("Mon terrain est-il soumis au PEB ?", FailingRetriever(), client)
    assert result["status"] == "abstained"
    assert result["abstention_reason"] == "document_absent_du_corpus"
    assert client.call_history == []
    assert classify_scope_abstention("Quelle règle du PEB s'applique ?")


def test_generation_context_excludes_unvalidated_table_pages() -> None:
    chunks = [
        {"id": "safe", "pages": [321]},
        {"id": "unsafe", "pages": [324, 325]},
    ]
    assert [item["id"] for item in filter_generation_context(chunks)] == ["safe"]


def test_dotenv_loader_keeps_existing_values(tmp_path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("LLM_PROVIDER=mock\nLLM_MODEL=test-model\n", encoding="utf-8")
    monkeypatch.setenv("LLM_MODEL", "environment-model")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    load_dotenv_if_present(env_file)
    assert os.environ["LLM_PROVIDER"] == "mock"
    assert os.environ["LLM_MODEL"] == "environment-model"


@pytest.mark.parametrize(
    ("text", "pages"),
    [
        ("Interdit [Article 1.2, p. 305].", [305]),
        ("Interdit [Article 1.2, p. 305-306].", [305, 306]),
        ("Interdit [Article 1.2, p. 305, 306].", [305, 306]),
        ("Interdit [Article 1.2, p. 305 et 306].", [305, 306]),
        ("Interdit (Article 1.2, p. 305).", [305]),
    ],
)
def test_citation_formats_are_parsed(text: str, pages: list[int]) -> None:
    citations = extract_citations(text)
    assert len(citations) == 1
    assert citations[0]["article"] == "1.2"
    assert citations[0]["pages"] == pages


def test_page_list_still_requires_every_page_in_context() -> None:
    # tolerant a la lecture, strict a la verification
    chunks = [{"id": "c1", "section_number": "1.2", "pages": [305]}]
    result = validate_citations_against_context(
        extract_citations("Interdit [Article 1.2, p. 305, 307]."), chunks
    )
    assert result["all_verified"] is False


def test_parenthesis_without_article_is_not_a_citation() -> None:
    assert extract_citations("Une hauteur (12 m) est autorisée.") == []
