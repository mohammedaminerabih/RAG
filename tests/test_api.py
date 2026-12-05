#!/usr/bin/env python3
# tests de l'api fastapi avec faux retriever et faux llm (ni reseau, ni modele)

import os
import sys

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from api import create_app
from llm_client import MockLLMClient


class FakeRetriever:
    def __init__(self) -> None:
        self.chunks = [{"id": f"c{i}"} for i in range(10)]
        self.calls: list[dict] = []

    def retrieve(self, query: str, top_k: int = 5, mode: str = "hybrid"):
        self.calls.append({"query": query, "top_k": top_k, "mode": mode})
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


class FailingLLM:
    def generate(self, prompt: str, system_prompt: str | None = None):
        raise RuntimeError("erreur API LLM 500")


def make_client(llm=None, retriever=None) -> TestClient:
    app = create_app(
        retriever=retriever or FakeRetriever(),
        llm_client=llm
        or MockLLMClient(
            default_response="Le retrait minimal est de 3 m [Article 1.3.2.1, p. 315]."
        ),
    )
    return TestClient(app)


def test_health_reports_loaded_components() -> None:
    with make_client() as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "chunks": 10, "llm": "MockLLMClient"}


def test_ask_returns_answer_with_verified_citation() -> None:
    with make_client() as client:
        response = client.post("/ask", json={"question": "Quel retrait par rapport aux voies ?"})
    body = response.json()
    assert response.status_code == 200
    assert body["status"] == "answered"
    assert body["citations_verified"] == 1
    assert body["citations_total"] == 1
    assert body["sources"][0]["section_number"] == "1.3.2.1"
    assert body["model"] == "mock-deterministic"


def test_ask_passes_top_k_and_mode_to_retriever() -> None:
    retriever = FakeRetriever()
    with make_client(retriever=retriever) as client:
        client.post("/ask", json={"question": "Quel retrait ?", "top_k": 3, "mode": "bm25"})
    assert retriever.calls[0]["mode"] == "bm25"
    # answer_question demande 2x top_k candidats avant filtrage
    assert retriever.calls[0]["top_k"] == 6


def test_ask_rejects_answer_with_unverified_citation() -> None:
    llm = MockLLMClient(default_response="Le retrait est de 5 m [Article 9.9, p. 999].")
    with make_client(llm=llm) as client:
        body = client.post("/ask", json={"question": "Quel retrait ?"}).json()
    assert body["status"] == "rejected"
    assert body["abstention_reason"] == "citation_invalide"


def test_ask_abstains_on_out_of_scope_question() -> None:
    retriever = FakeRetriever()
    with make_client(retriever=retriever) as client:
        body = client.post("/ask", json={"question": "Que dit le PPRI sur ma parcelle ?"}).json()
    assert body["status"] == "abstained"
    assert body["model"] == "application-scope-guard"
    assert retriever.calls == []


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": "x" * 1001},
        {"question": "Quel retrait ?", "top_k": 0},
        {"question": "Quel retrait ?", "top_k": 11},
        {"question": "Quel retrait ?", "mode": "sql"},
    ],
)
def test_ask_rejects_invalid_payloads(payload: dict) -> None:
    with make_client() as client:
        response = client.post("/ask", json=payload)
    assert response.status_code == 422


def test_ask_rejects_whitespace_only_question() -> None:
    with make_client() as client:
        response = client.post("/ask", json={"question": "   "})
    assert response.status_code == 422


def test_llm_failure_returns_502_without_internal_detail() -> None:
    with make_client(llm=FailingLLM()) as client:
        response = client.post("/ask", json={"question": "Quel retrait ?"})
    assert response.status_code == 502
    assert "500" not in response.json()["detail"]
