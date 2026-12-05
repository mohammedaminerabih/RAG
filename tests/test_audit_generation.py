#!/usr/bin/env python3
# tests de l'audit de fidelite avec faux retriever et faux llm

import csv
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from audit_generation import (
    audit_question,
    build_review_markdown,
    score_grades,
    summarize_audit,
    write_grades_template,
)
from llm_client import MockLLMClient

CHUNK = {
    "rank": 1,
    "id": "c-clotures",
    "section_number": "2.4.2.2",
    "title": "Clôtures nouvelles",
    "pages": [331],
    "text": "La hauteur totale des clôtures ne peut excéder 2 m.",
}


class FakeRetriever:
    chunks = [CHUNK]

    def retrieve(self, query: str, top_k: int = 5, mode: str = "hybrid"):
        return [dict(CHUNK)]


def item(**overrides):
    base = {
        "id": "T-1",
        "category": "clotures",
        "answerable": True,
        "question": "Quelle hauteur pour les clôtures ?",
        "expected_chunk_ids": ["c-clotures"],
        "expected_section_numbers": ["2.4.2.2"],
        "justification": "2 m en limites séparatives.",
    }
    return {**base, **overrides}


def test_audit_question_records_citation_and_context() -> None:
    llm = MockLLMClient(default_response="2 m [Article 2.4.2.2, p. 331].")
    record = audit_question(item(), FakeRetriever(), llm)
    assert record["status"] == "answered"
    assert record["cited_sections"] == ["2.4.2.2"]
    assert record["expected_in_context"] is True
    assert record["cites_expected_section"] is True
    assert record["citations_verified"] == record["citations_total"] == 1


def test_audit_question_detects_wrong_article() -> None:
    llm = MockLLMClient(default_response="3 m [Article 9.9, p. 999].")
    record = audit_question(item(), FakeRetriever(), llm)
    assert record["status"] == "rejected"
    assert record["cites_expected_section"] is False


def make_record(answerable, status, verified=0, total=0, cites=False, in_context=True):
    return {
        "answerable": answerable,
        "status": status,
        "citations_verified": verified,
        "citations_total": total,
        "cites_expected_section": cites,
        "expected_in_context": in_context,
        "latency_s": 2.0,
    }


def test_summary_separates_answerable_and_out_of_scope() -> None:
    records = [
        make_record(True, "answered", 1, 1, cites=True),
        make_record(True, "answered", 1, 1, cites=False),
        make_record(True, "rejected", 0, 1, in_context=False),
        make_record(True, "abstained"),
        make_record(False, "abstained"),
        make_record(False, "answered", 1, 1),
    ]
    summary = summarize_audit(records)
    a, u = summary["answerable"], summary["unanswerable"]
    assert (a["total"], a["answered"], a["rejected"], a["abstained"]) == (4, 2, 1, 1)
    assert a["answered_rate"] == 0.5
    assert a["cites_expected_section_rate"] == 0.5
    assert a["expected_in_context_rate"] == 0.75
    assert u["correct_refusal_rate"] == 0.5
    assert summary["citations"] == {"verified": 3, "total": 4, "precision": 0.75}


def test_grades_template_lists_only_answered_answerable(tmp_path) -> None:
    records = [
        {"id": "A", "answerable": True, "status": "answered"},
        {"id": "B", "answerable": True, "status": "rejected"},
        {"id": "C", "answerable": False, "status": "answered"},
    ]
    path = tmp_path / "grades.csv"
    assert write_grades_template(records, path) == 1
    with path.open(encoding="utf-8") as file:
        assert [row["id"] for row in csv.DictReader(file)] == ["A"]


def write_grades(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "grade", "comment"])
        writer.writerows(rows)


def test_score_grades_computes_rates(tmp_path) -> None:
    path = tmp_path / "grades.csv"
    write_grades(path, [["A", "correcte", ""], ["B", "Partielle", "oubli"], ["C", "correcte", ""]])
    scores = score_grades(path)
    assert (scores["correcte"], scores["partielle"], scores["fausse"]) == (2, 1, 0)
    assert scores["correcte_rate"] == pytest.approx(0.6667)


@pytest.mark.parametrize("grade", ["", "bof"])
def test_score_grades_refuses_missing_or_invalid(tmp_path, grade) -> None:
    path = tmp_path / "grades.csv"
    write_grades(path, [["A", "correcte", ""], ["B", grade, ""]])
    with pytest.raises(ValueError):
        score_grades(path)


def test_review_markdown_shows_answer_reference_and_source() -> None:
    llm = MockLLMClient(default_response="2 m [Article 2.4.2.2, p. 331].")
    record = audit_question(item(), FakeRetriever(), llm)
    stored_chunk = {
        "id": "c-clotures",
        "section_number": "2.4.2.2",
        "content": CHUNK["text"],
        "metadata": {"pages": [331]},
    }
    text = build_review_markdown([record], {"c-clotures": stored_chunk})
    assert "à noter" in text
    assert "2 m [Article 2.4.2.2, p. 331]." in text
    assert "2 m en limites séparatives." in text
    assert "> La hauteur totale des clôtures" in text
    assert "(p. 331)" in text
