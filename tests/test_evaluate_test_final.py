#!/usr/bin/env python3
# tests des garde-fous de l'evaluation finale sur le jeu gele

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from evaluate_test_final import load_dev_decision, per_question_ranks, summarize


def write_json(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_dev_decision_is_read_from_comparison(tmp_path) -> None:
    path = write_json(
        tmp_path / "c.json",
        {
            "dataset": {"split": "dev"},
            "comparison_date": "2026-11-15",
            "decision": {"hybrid_retained": True},
        },
    )
    assert load_dev_decision(path) == {
        "retained_method": "hybrid",
        "decided_on": "dev",
        "decision_date": "2026-11-15",
    }


@pytest.mark.parametrize(
    "payload",
    [
        {"dataset": {"split": "test"}, "decision": {"hybrid_retained": True}},
        {"dataset": {"split": "dev"}, "decision": {}},
    ],
)
def test_missing_or_non_dev_decision_is_refused(tmp_path, payload) -> None:
    # le choix de methode ne doit jamais venir du jeu de test
    with pytest.raises(ValueError):
        load_dev_decision(write_json(tmp_path / "c.json", payload))


def test_summary_and_ranks_skip_unanswerable_questions() -> None:
    def report(rank):
        return {
            "metrics": {"recall_at_k": {"1": 1.0 if rank == 1 else 0.0}, "mrr": 1 / rank},
            "questions": [
                {"id": "T1", "answerable": True, "first_relevant_chunk_rank": rank},
                {"id": "T2", "answerable": False},
            ],
        }

    reports = {"dense": report(2), "hybrid": report(1)}
    assert summarize(reports, (1,)) == {
        "dense": {"recall@1": 0.0, "mrr": 0.5},
        "hybrid": {"recall@1": 1.0, "mrr": 1.0},
    }
    assert per_question_ranks(reports) == [{"id": "T1", "ranks": {"dense": 2, "hybrid": 1}}]
