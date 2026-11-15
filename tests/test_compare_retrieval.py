#!/usr/bin/env python3
"""Unit tests for retrieval comparison logic and decision making on dev set."""

import json
import os
from pathlib import Path
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from compare_retrieval import compare_retrieval_methods_on_dev, print_comparison_summary


def test_comparison_summary_table_structure_and_decision() -> None:
    # Verify existing results/retrieval_comparison_dev.json if present
    res_path = Path("results/retrieval_comparison_dev.json")
    if not res_path.is_file():
        pytest.skip("Rapport comparatif non encore généré sur disque.")

    with res_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    assert "summary_table" in data
    assert "decision" in data
    assert "question_level_comparison" in data
    assert "full_reports" in data

    decision = data["decision"]
    assert decision["hybrid_retained"] is True
    assert decision["degraded_questions_count"] == 0
    assert decision["improved_questions_count"] >= 1
    assert decision["hybrid_mrr"] > decision["dense_mrr"]

    # Check question-level ranks
    q_map = {q["question_id"]: q for q in data["question_level_comparison"]}
    # DEV-04 (bike parking) must be improved or maintained
    assert q_map["DEV-04"]["ranks"]["hybrid"] <= q_map["DEV-04"]["ranks"]["dense"]
    # DEV-05 (EPT) was improved from #3 to #1
    assert q_map["DEV-05"]["ranks"]["hybrid"] == 1
