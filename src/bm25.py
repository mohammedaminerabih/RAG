#!/usr/bin/env python3
"""
BM25 (Best Matching 25) Okapi implementation for French regulatory text.

A pure-Python, zero-dependency BM25 retriever tailored for French legal and urban
planning documents (retaining numbers, articles, and accented vocabulary).
"""

import math
import re
import unicodedata
from collections import Counter
from typing import Any

# Default BM25 Okapi hyperparameters
DEFAULT_K1 = 1.5
DEFAULT_B = 0.75

# Basic French stopwords that carry virtually no domain-specific discriminative power
FRENCH_STOPWORDS = {
    "a",
    "au",
    "aux",
    "avec",
    "ce",
    "ces",
    "dans",
    "de",
    "des",
    "du",
    "elle",
    "en",
    "et",
    "eux",
    "il",
    "ils",
    "je",
    "la",
    "le",
    "les",
    "leur",
    "lui",
    "ma",
    "mais",
    "me",
    "même",
    "mes",
    "moi",
    "mon",
    "ne",
    "nos",
    "notre",
    "nous",
    "on",
    "ou",
    "par",
    "pas",
    "pour",
    "qu",
    "que",
    "qui",
    "sa",
    "se",
    "ses",
    "son",
    "sur",
    "ta",
    "te",
    "tes",
    "toi",
    "ton",
    "tu",
    "un",
    "une",
    "vos",
    "votre",
    "vous",
    "c",
    "d",
    "j",
    "l",
    "m",
    "n",
    "s",
    "t",
    "y",
}


def tokenize_french(text: str, remove_stopwords: bool = False) -> list[str]:
    """
    Tokenize French regulatory text into normalized terms.

    Preserves:
    - Accents in NFC form
    - Section numbers and floats (e.g. '1.3.2.1', '100', '2.5')
    - Alphanumeric domain terms (e.g. 'hf', 'ht', 'm2', 'm²')
    """
    if not isinstance(text, str):
        return []
    normalized = unicodedata.normalize("NFC", text.casefold())
    # Replace non-breaking spaces, apostrophes and dashes with standard characters
    normalized = normalized.replace("\u00a0", " ").replace("’", "'").replace("'", " ")

    # Extract alphanumeric tokens, including dotted numbers like '1.4.2.1'
    tokens = re.findall(r"\b\d+(?:\.\d+)*\b|[\w²]+", normalized, flags=re.UNICODE)
    if remove_stopwords:
        tokens = [t for t in tokens if t not in FRENCH_STOPWORDS and len(t) > 1]
    return tokens


class BM25Okapi:
    """
    BM25 Okapi probabilistic retrieval model.

    IDF formula uses the Robertson-Spärck Jones formulation with floor at 0:
    IDF(q) = ln((N - n(q) + 0.5) / (n(q) + 0.5) + 1.0)
    """

    def __init__(
        self,
        corpus: list[str],
        doc_ids: list[str] | None = None,
        k1: float = DEFAULT_K1,
        b: float = DEFAULT_B,
        remove_stopwords: bool = False,
    ):
        if not corpus:
            raise ValueError("Le corpus BM25 ne peut pas être vide.")
        if k1 < 0:
            raise ValueError(f"k1 doit être positif ou nul (reçu {k1}).")
        if not (0.0 <= b <= 1.0):
            raise ValueError(f"b doit être compris entre 0.0 et 1.0 (reçu {b}).")

        self.k1 = k1
        self.b = b
        self.remove_stopwords = remove_stopwords
        self.doc_ids = (
            list(doc_ids) if doc_ids is not None else [str(i) for i in range(len(corpus))]
        )
        if len(self.doc_ids) != len(corpus):
            raise ValueError(
                f"Nombre de doc_ids ({len(self.doc_ids)}) différent de la taille du corpus ({len(corpus)})."
            )

        self.corpus_size = len(corpus)
        self.doc_lengths: list[int] = []
        self.doc_term_freqs: list[Counter[str]] = []
        self.df: Counter[str] = Counter()

        for doc_text in corpus:
            tokens = tokenize_french(doc_text, remove_stopwords=self.remove_stopwords)
            self.doc_lengths.append(len(tokens))
            term_freq = Counter(tokens)
            self.doc_term_freqs.append(term_freq)
            for term in term_freq:
                self.df[term] += 1

        self.avg_doc_len = sum(self.doc_lengths) / self.corpus_size if self.corpus_size > 0 else 0.0

        # Precompute IDF for all vocabulary terms
        self.idf: dict[str, float] = {}
        for term, freq in self.df.items():
            # Standard positive IDF formula
            self.idf[term] = math.log((self.corpus_size - freq + 0.5) / (freq + 0.5) + 1.0)

    def get_scores(self, query: str) -> list[float]:
        """Compute BM25 scores for a query across all indexed documents."""
        query_tokens = tokenize_french(query, remove_stopwords=self.remove_stopwords)
        scores = [0.0] * self.corpus_size
        if not query_tokens or self.avg_doc_len == 0.0:
            return scores

        query_term_freq = Counter(query_tokens)

        # okapi bm25 classique : chaque terme distinct de la requete compte une fois
        for term in query_term_freq:
            if term not in self.idf:
                continue
            idf_val = self.idf[term]
            for doc_idx, term_freqs in enumerate(self.doc_term_freqs):
                tf = term_freqs.get(term, 0)
                if tf == 0:
                    continue
                doc_len = self.doc_lengths[doc_idx]
                denominator = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avg_doc_len))
                numerator = tf * (self.k1 + 1.0)
                scores[doc_idx] += idf_val * (numerator / denominator)

        return scores

    def rank(self, query: str, top_k: int | None = None) -> list[tuple[str, float, int]]:
        """
        Rank documents for a query.

        Returns:
            list of tuples: (doc_id, score, doc_idx) sorted descending by score.
        """
        scores = self.get_scores(query)
        # Tie-breaker on doc_idx for deterministic output
        ranked_indices = sorted(
            range(self.corpus_size),
            key=lambda idx: (scores[idx], -idx),
            reverse=True,
        )
        if top_k is not None:
            ranked_indices = ranked_indices[:top_k]

        return [(self.doc_ids[idx], scores[idx], idx) for idx in ranked_indices]


def build_bm25_from_chunks(
    chunks: list[dict[str, Any]],
    k1: float = DEFAULT_K1,
    b: float = DEFAULT_B,
    remove_stopwords: bool = False,
) -> BM25Okapi:
    """
    Build a BM25Okapi instance directly from validated chunk dictionaries.

    Includes section context (section_number and title) to match dense passage format.
    """
    corpus: list[str] = []
    doc_ids: list[str] = []
    for chunk in chunks:
        cid = chunk["id"]
        sec = chunk.get("section_number", "")
        title = chunk.get("title", "")
        text = chunk.get("content") or chunk.get("text", "")
        # Rich document representation including article hierarchy
        passage_text = f"Article {sec} {title}\n{text}".strip()
        corpus.append(passage_text)
        doc_ids.append(cid)

    return BM25Okapi(
        corpus=corpus,
        doc_ids=doc_ids,
        k1=k1,
        b=b,
        remove_stopwords=remove_stopwords,
    )
