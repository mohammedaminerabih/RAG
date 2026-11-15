#!/usr/bin/env python3
"""Unit tests for the BM25 Okapi lexical retriever and French tokenizer."""

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from bm25 import (
    BM25Okapi,
    FRENCH_STOPWORDS,
    build_bm25_from_chunks,
    tokenize_french,
)


def test_tokenize_french_preserves_accents_and_legal_numbers() -> None:
    text = "L'article 1.4.2.1 prévoit une hauteur HF de 10 mètres et 50 m² d'emprise."
    tokens = tokenize_french(text)
    assert "article" in tokens
    assert "1.4.2.1" in tokens
    assert "hauteur" in tokens
    assert "hf" in tokens
    assert "10" in tokens
    assert "mètres" in tokens
    assert "50" in tokens
    assert "m²" in tokens


def test_tokenize_french_stopwords_filter() -> None:
    text = "Le règlement pour la zone de Bordeaux"
    tokens_no_filter = tokenize_french(text, remove_stopwords=False)
    assert "le" in tokens_no_filter
    assert "pour" in tokens_no_filter

    tokens_filtered = tokenize_french(text, remove_stopwords=True)
    assert "le" not in tokens_filtered
    assert "pour" not in tokens_filtered
    assert "règlement" in tokens_filtered
    assert "zone" in tokens_filtered
    assert "bordeaux" in tokens_filtered


def test_bm25_rejects_empty_corpus_or_invalid_params() -> None:
    with pytest.raises(ValueError, match="ne peut pas être vide"):
        BM25Okapi([])

    with pytest.raises(ValueError, match="k1 doit être positif"):
        BM25Okapi(["un texte"], k1=-0.5)

    with pytest.raises(ValueError, match="b doit être compris entre 0.0 et 1.0"):
        BM25Okapi(["un texte"], b=1.5)

    with pytest.raises(ValueError, match="Nombre de doc_ids"):
        BM25Okapi(["doc1", "doc2"], doc_ids=["id1"])


def test_bm25_idf_is_positive_and_ranks_rare_terms_higher() -> None:
    corpus = [
        "stationnement pour vélos dans la cour",
        "stationnement pour véhicules motorisés",
        "espaces verts et pleine terre",
    ]
    bm25 = BM25Okapi(corpus, doc_ids=["d1", "d2", "d3"])

    # "stationnement" appears in 2/3 documents; "vélos" appears in 1/3
    assert bm25.idf["vélos"] > bm25.idf["stationnement"]
    assert all(idf >= 0.0 for idf in bm25.idf.values())


def test_bm25_ranking_retrieves_relevant_document() -> None:
    corpus = [
        "Les constructions doivent respecter un retrait de 3 mètres par rapport aux voies publiques.",
        "Le stationnement des vélos doit être aménagé à moins de 100 mètres de la parcelle.",
        "Les toitures terrasses sont autorisées sous réserve d'isolation.",
    ]
    bm25 = BM25Okapi(corpus, doc_ids=["retrait", "velos", "toiture"])

    # Query for bicycles
    ranked = bm25.rank("stationnement vélos 100 mètres", top_k=3)
    assert ranked[0][0] == "velos"
    assert ranked[0][1] > 0.0
    assert ranked[1][0] in {"retrait", "toiture"}

    # Query for roof
    ranked_toiture = bm25.rank("toitures terrasses", top_k=1)
    assert ranked_toiture[0][0] == "toiture"


def test_build_bm25_from_chunks_integrates_section_metadata() -> None:
    synthetic_chunks = [
        {
            "id": "UM8-1.4.2.1-01",
            "section_number": "1.4.2.1",
            "title": "Stationnement des vélos",
            "text": "Le stationnement des vélos peut être déporté.",
        },
        {
            "id": "UM8-1.4.1.1-01",
            "section_number": "1.4.1.1",
            "title": "Stationnement motorisé",
            "text": "Le stationnement automobile est sur la parcelle.",
        },
    ]
    bm25 = build_bm25_from_chunks(synthetic_chunks)
    assert bm25.corpus_size == 2
    # The section number itself is indexed and retrievable
    ranked = bm25.rank("1.4.2.1", top_k=1)
    assert ranked[0][0] == "UM8-1.4.2.1-01"
