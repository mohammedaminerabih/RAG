#!/usr/bin/env python3
# api rest du rag um8 : expose answer_question() via fastapi
# lancement local : uvicorn api:app --app-dir src --port 8000

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from embedding_config import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_INDEX_PATH,
    DEFAULT_METADATA_PATH,
    DEFAULT_TOP_K,
)
from generate_answer import answer_question
from llm_client import get_llm_client

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAX_TOP_K = 10
MAX_QUESTION_CHARS = 1000


class AskRequest(BaseModel):
    # pydantic valide la requete avant qu'elle n'atteigne le code metier
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=MAX_TOP_K)
    mode: Literal["hybrid", "dense", "bm25"] = "hybrid"


class Source(BaseModel):
    rank: int
    id: str
    section_number: str
    title: str
    pages: list[int]


class AskResponse(BaseModel):
    question: str
    status: Literal["answered", "abstained", "rejected"]
    answer: str
    abstained: bool
    abstention_reason: str | None
    citations_verified: int
    citations_total: int
    sources: list[Source]
    model: str


def build_retriever() -> Any:
    # charge l'index faiss, les chunks et le modele e5 une seule fois au demarrage
    os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".cache" / "huggingface"))
    import faiss
    from sentence_transformers import SentenceTransformer

    from hybrid_retrieval import HybridRetriever
    from retrieve import load_artifacts, load_embedding_model

    chunks, index, _, vector_to_id = load_artifacts(
        chunks_path=PROJECT_ROOT / DEFAULT_CHUNKS_PATH,
        index_path=PROJECT_ROOT / DEFAULT_INDEX_PATH,
        metadata_path=PROJECT_ROOT / DEFAULT_METADATA_PATH,
        faiss_module=faiss,
    )
    return HybridRetriever(
        chunks=chunks,
        index=index,
        vector_to_id=vector_to_id,
        embedding_model=load_embedding_model(SentenceTransformer),
    )


def create_app(retriever: Any = None, llm_client: Any = None) -> FastAPI:
    # les tests injectent de faux composants ; en production on charge les vrais
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.retriever = retriever if retriever is not None else build_retriever()
        app.state.llm_client = llm_client if llm_client is not None else get_llm_client()
        yield

    app = FastAPI(
        title="RAG UM8 — règlement d'urbanisme de Bordeaux",
        description="Réponses avec citations vérifiées et abstention hors périmètre.",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health(request: Request) -> dict[str, Any]:
        state = request.app.state
        return {
            "status": "ok",
            "chunks": len(getattr(state.retriever, "chunks", [])),
            "llm": type(state.llm_client).__name__,
        }

    @app.post("/ask", response_model=AskResponse)
    def ask(payload: AskRequest, request: Request) -> AskResponse:
        # def (pas async) : fastapi execute l'appel bloquant dans un thread
        state = request.app.state
        try:
            result = answer_question(
                question=payload.question,
                retriever=state.retriever,
                llm_client=state.llm_client,
                top_k=payload.top_k,
                mode=payload.mode,
            )
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except RuntimeError as error:
            # erreur du fournisseur llm : on ne renvoie pas le detail interne
            raise HTTPException(status_code=502, detail="Service LLM indisponible.") from error

        citations = result["citations"]
        return AskResponse(
            question=result["question"],
            status=result["status"],
            answer=result["answer"],
            abstained=result["abstained"],
            abstention_reason=result["abstention_reason"],
            citations_verified=citations["verified_count"],
            citations_total=citations["total_citations"],
            sources=result["retrieved_sources"],
            model=result["model"],
        )

    return app


app = create_app()
