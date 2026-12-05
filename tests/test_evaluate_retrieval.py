import copy
import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from evaluate_retrieval import (
    compute_retrieval_metrics,
    evaluate_dataset,
    format_evaluation_summary,
    save_evaluation_report,
    score_question_retrieval,
    validate_disjoint_splits,
    validate_evaluation_dataset,
    validate_ks,
)


@pytest.fixture
def sample_chunks():
    return [
        {
            "id": "c-101",
            "section_number": "1.1",
            "title": "Destination des constructions",
            "content": "Les définitions sont communes aux zones.",
            "metadata": {"pages": [303]},
        },
        {
            "id": "c-102",
            "section_number": "1.2",
            "title": "Occupations interdites",
            "content": "Les dépôts de ferrailles sont interdits.",
            "metadata": {"pages": [305, 306]},
        },
        {
            "id": "c-201",
            "section_number": "2.1.4",
            "title": "Espaces en pleine terre",
            "content": "Définition des espaces en pleine terre.",
            "metadata": {"pages": [321]},
        },
        {
            "id": "c-table-322",
            "section_number": "2.1.5",
            "title": "Coefficient de végétalisation",
            "content": "Tableau de pondération CV.",
            "metadata": {"pages": [322]},
        },
        {
            "id": "c-table-324",
            "section_number": "2.2.1",
            "title": "Constructions neuves",
            "content": "Tableau des règles morphologiques.",
            "metadata": {"pages": [324]},
        },
    ]


@pytest.fixture
def sample_dev_dataset():
    return {
        "schema_version": 1,
        "dataset_id": "sample_dev",
        "split": "dev",
        "frozen": False,
        "excluded_table_pages": [322, 324],
        "questions": [
            {
                "id": "DEV-01",
                "split": "dev",
                "category": "definitions",
                "question": "Les définitions de destination sont-elles communes aux zones ?",
                "answerable": True,
                "expected_chunk_ids": ["c-101"],
                "expected_section_numbers": ["1.1"],
                "expected_pages": [303],
                "justification": "Article 1.1 p. 303.",
            },
            {
                "id": "DEV-02",
                "split": "dev",
                "category": "interdictions",
                "question": "Les dépôts de ferrailles sont-ils autorisés ?",
                "answerable": True,
                "expected_chunk_ids": ["c-102"],
                "expected_section_numbers": ["1.2"],
                "expected_pages": [305, 306],
                "justification": "Article 1.2 p. 305-306.",
            },
            {
                "id": "DEV-03",
                "split": "dev",
                "category": "hors_perimetre_plan_zonage",
                "question": "Ma parcelle rue Victor Hugo est-elle en secteur SMS ?",
                "answerable": False,
                "expected_chunk_ids": [],
                "expected_section_numbers": [],
                "expected_pages": [],
                "related_section_numbers": ["1.3.3.1"],
                "abstention_reason": "Nécessite le plan de zonage.",
                "justification": "Hors périmètre du règlement écrit seul.",
            },
        ],
    }


@pytest.fixture
def sample_test_dataset():
    return {
        "schema_version": 1,
        "dataset_id": "sample_test",
        "split": "test",
        "frozen": True,
        "excluded_table_pages": [322, 324],
        "questions": [
            {
                "id": "TEST-01",
                "split": "test",
                "category": "morphologie",
                "question": "Comment sont définis les espaces en pleine terre ?",
                "answerable": True,
                "expected_chunk_ids": ["c-201"],
                "expected_section_numbers": ["2.1.4"],
                "expected_pages": [321],
                "justification": "Article 2.1.4 p. 321.",
            }
        ],
    }


def test_validate_ks_sorts_and_rejects_invalid_values():
    assert validate_ks([10, 1, 5, 3], total_chunks=10) == (1, 3, 5, 10)
    with pytest.raises(ValueError, match="vide"):
        validate_ks([])
    with pytest.raises(ValueError, match="dupliqués"):
        validate_ks([1, 5, 5])
    with pytest.raises(ValueError, match="dépasse"):
        validate_ks([1, 15], total_chunks=10)


def test_validate_evaluation_dataset_accepts_valid_dev_and_test(
    sample_chunks, sample_dev_dataset, sample_test_dataset
):
    assert (
        validate_evaluation_dataset(sample_dev_dataset, sample_chunks, "dev") == sample_dev_dataset
    )
    assert (
        validate_evaluation_dataset(sample_test_dataset, sample_chunks, "test")
        == sample_test_dataset
    )


@pytest.mark.parametrize(
    "mutator,error_pattern",
    [
        (lambda d: d.update(split="invalid"), "split invalide"),
        (lambda d: d.update(split="test", frozen=False), "frozen"),
        (lambda d: d["questions"][0].update(id="DEV-02"), "Identifiant de question dupliqué"),
        (
            lambda d: d["questions"][1].update(
                question="  les définitions de destination sont-elles communes aux zones ? "
            ),
            "Texte de question dupliqué",
        ),
        (lambda d: d["questions"][0].update(expected_chunk_ids=[]), "ne peut pas être vide"),
        (lambda d: d["questions"][0].update(expected_chunk_ids=["unknown"]), "introuvables"),
        (
            lambda d: d["questions"][0].update(expected_section_numbers=["9.9"]),
            "expected_section_numbers",
        ),
        (lambda d: d["questions"][0].update(expected_pages=[999]), "expected_pages"),
        (
            lambda d: d["questions"][0].update(
                expected_chunk_ids=["c-table-322"],
                expected_section_numbers=["2.1.5"],
                expected_pages=[322],
            ),
            "page de tableau exclue",
        ),
        (
            lambda d: d["questions"][0].update(
                expected_chunk_ids=["c-table-324"],
                expected_section_numbers=["2.2.1"],
                expected_pages=[324],
            ),
            "page de tableau exclue",
        ),
        (
            lambda d: d["questions"][2].update(expected_chunk_ids=["c-101"]),
            "expected_\\* doivent être vides",
        ),
        (lambda d: d["questions"][2].update(abstention_reason=" "), "abstention_reason"),
    ],
)
def test_validate_evaluation_dataset_rejects_invalid_entries(
    sample_chunks, sample_dev_dataset, mutator, error_pattern
):
    broken = copy.deepcopy(sample_dev_dataset)
    mutator(broken)
    with pytest.raises(ValueError, match=error_pattern):
        validate_evaluation_dataset(broken, sample_chunks)


def test_validate_disjoint_splits_detects_shared_ids_or_questions(
    sample_dev_dataset, sample_test_dataset
):
    validate_disjoint_splits(sample_dev_dataset, sample_test_dataset)

    shared_id_test = copy.deepcopy(sample_test_dataset)
    shared_id_test["questions"][0]["id"] = "DEV-01"
    with pytest.raises(ValueError, match="Identifiants partagés"):
        validate_disjoint_splits(sample_dev_dataset, shared_id_test)

    shared_text_test = copy.deepcopy(sample_test_dataset)
    shared_text_test["questions"][0]["question"] = "Les dépôts de ferrailles sont-ils autorisés ?"
    with pytest.raises(ValueError, match="Questions identiques"):
        validate_disjoint_splits(sample_dev_dataset, shared_text_test)


def test_score_and_compute_metrics_handle_answerable_and_abstention_questions(
    sample_dev_dataset,
):
    retrieved_q1 = [
        {
            "rank": 1,
            "score": 0.91,
            "chunk_id": "c-101",
            "section_number": "1.1",
            "title": "T1",
            "pages": [303],
        },
        {
            "rank": 2,
            "score": 0.80,
            "chunk_id": "c-102",
            "section_number": "1.2",
            "title": "T2",
            "pages": [305],
        },
        {
            "rank": 3,
            "score": 0.70,
            "chunk_id": "c-201",
            "section_number": "2.1.4",
            "title": "T3",
            "pages": [321],
        },
    ]
    retrieved_q2 = [
        {
            "rank": 1,
            "score": 0.88,
            "chunk_id": "c-201",
            "section_number": "2.1.4",
            "title": "T3",
            "pages": [321],
        },
        {
            "rank": 2,
            "score": 0.85,
            "chunk_id": "c-101",
            "section_number": "1.1",
            "title": "T1",
            "pages": [303],
        },
        {
            "rank": 3,
            "score": 0.82,
            "chunk_id": "c-102",
            "section_number": "1.2",
            "title": "T2",
            "pages": [305],
        },
    ]

    r1 = score_question_retrieval(sample_dev_dataset["questions"][0], retrieved_q1, ks=(1, 2, 3))
    r2 = score_question_retrieval(sample_dev_dataset["questions"][1], retrieved_q2, ks=(1, 2, 3))
    r3 = score_question_retrieval(sample_dev_dataset["questions"][2], retrieved_q1, ks=(1, 2, 3))

    assert r1["first_relevant_chunk_rank"] == 1
    assert r1["reciprocal_rank"] == 1.0
    assert r1["hit_at_k"] == {"1": True, "2": True, "3": True}

    assert r2["first_relevant_chunk_rank"] == 3
    assert r2["reciprocal_rank"] == pytest.approx(1.0 / 3.0, abs=1e-5)
    assert r2["hit_at_k"] == {"1": False, "2": False, "3": True}

    assert r3["answerable"] is False
    assert r3["first_relevant_chunk_rank"] is None
    assert r3["hit_at_k"] is None

    metrics = compute_retrieval_metrics([r1, r2, r3], ks=(1, 2, 3))
    assert metrics["total_questions"] == 3
    assert metrics["answerable_questions"] == 2
    assert metrics["unanswerable_questions"] == 1
    assert metrics["recall_at_k"] == {"1": 0.5, "2": 0.5, "3": 1.0}
    assert metrics["mrr"] == pytest.approx((1.0 + 1.0 / 3.0) / 2.0, abs=1e-4)


def test_evaluate_dataset_end_to_end_and_report_saving(sample_chunks, sample_dev_dataset):
    def fake_retriever(question: str, top_k: int):
        return [
            {
                "rank": idx + 1,
                "score": 1.0 - idx * 0.1,
                "chunk_id": chunk["id"],
                "section_number": chunk["section_number"],
                "title": chunk["title"],
                "pages": chunk["metadata"]["pages"],
            }
            for idx, chunk in enumerate(sample_chunks[:top_k])
        ]

    report = evaluate_dataset(
        dataset=sample_dev_dataset,
        chunks=sample_chunks,
        retriever_fn=fake_retriever,
        ks=(1, 3, 5),
        dataset_path="data/evaluation/um8_dev_questions.json",
        dataset_sha256="a" * 64,
        chunks_sha256="b" * 64,
    )
    summary_text = format_evaluation_summary(report)
    assert "Recall@1  (chunk)   : 0.5000 (1/2)" in summary_text
    assert "Recall@3  (chunk)   : 1.0000 (2/2)" in summary_text
    assert "MRR (chunk)         : 0.7500" in summary_text

    base_tmp = Path(__file__).resolve().parents[1] / ".pytest_tmp"
    base_tmp.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base_tmp) as tmp_dir:
        out_file = Path(tmp_dir) / "report.json"
        save_evaluation_report(report, out_file)
        saved = json.loads(out_file.read_text(encoding="utf-8"))
        assert saved["metrics"]["mrr"] == 0.75


def test_committed_dev_and_test_datasets_are_valid_and_disjoint():
    root = Path(__file__).resolve().parents[1]
    chunks = json.loads(
        (root / "data" / "chunked" / "um8_chunks.json").read_text(encoding="utf-8")
    )["chunks"]
    dev_data = json.loads(
        (root / "data" / "evaluation" / "um8_dev_questions.json").read_text(encoding="utf-8")
    )
    test_data = json.loads(
        (root / "data" / "evaluation" / "um8_test_questions.json").read_text(encoding="utf-8")
    )

    validate_evaluation_dataset(dev_data, chunks, expected_split="dev")
    validate_evaluation_dataset(test_data, chunks, expected_split="test")
    validate_disjoint_splits(dev_data, test_data)

    assert len(dev_data["questions"]) == 10
    assert sum(1 for q in dev_data["questions"] if q["answerable"]) == 8
    assert sum(1 for q in dev_data["questions"] if not q["answerable"]) == 2

    assert test_data["frozen"] is True
    assert len(test_data["questions"]) == 25
    assert sum(1 for q in test_data["questions"] if q["answerable"]) == 20
    assert sum(1 for q in test_data["questions"] if not q["answerable"]) == 5
