#!/usr/bin/env python3
"""Query the local FAISS dense index for UM8 regulatory chunks."""

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

from build_index import (
    sha256_file,
    validate_chunks,
    validate_embeddings,
)
from embedding_config import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_INDEX_PATH,
    DEFAULT_METADATA_PATH,
    DEFAULT_TOP_K,
    DEVICE,
    EMBEDDING_DIMENSION,
    MAX_SEQUENCE_TOKENS,
    MODEL_ID,
    MODEL_REVISION,
    QUERY_PREFIX,
)


def validate_query(query: Any) -> str:
    """Reject empty or non-string queries before encoding."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("La question doit être une chaîne non vide.")
    return query.strip()


def validate_top_k(top_k: Any, total_chunks: int | None = None) -> int:
    """Reject invalid top-k bounds rather than returning padded -1 FAISS rows."""
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k doit être un entier strictement positif.")
    if total_chunks is not None and top_k > total_chunks:
        raise ValueError(
            f"top_k ({top_k}) dépasse le nombre de chunks indexés ({total_chunks})."
        )
    return top_k


def format_query(query: str) -> str:
    """Add the query prefix required by multilingual E5."""
    cleaned = validate_query(query)
    return f"{QUERY_PREFIX}{cleaned}"


def validate_query_length(
    query: str,
    tokenizer: Any,
    max_sequence_tokens: int = MAX_SEQUENCE_TOKENS,
) -> int:
    """Fail rather than silently truncating a long user query."""
    formatted = format_query(query)
    encoded = tokenizer([formatted], add_special_tokens=True, truncation=False)
    token_ids = encoded["input_ids"][0]
    token_count = len(token_ids)
    if token_count > max_sequence_tokens:
        raise ValueError(
            f"La question dépasse la limite de {max_sequence_tokens} tokens "
            f"({token_count} tokens)."
        )
    return token_count


def encode_query(
    query: str,
    model: Any,
    expected_dimension: int = EMBEDDING_DIMENSION,
) -> np.ndarray:
    """Encode a single user query into an L2-normalized float32 vector."""
    formatted = format_query(query)
    embeddings = model.encode(
        [formatted],
        batch_size=1,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return validate_embeddings(embeddings, expected_rows=1, expected_dimension=expected_dimension)


def validate_index_metadata(
    metadata: Any,
    chunks: list[dict[str, Any]],
    index_ntotal: int,
    index_dimension: int,
    expected_chunks_sha256: str | None = None,
    expected_dimension: int = EMBEDDING_DIMENSION,
) -> list[str]:
    """Ensure index metadata, chunk corpus, and FAISS index are aligned."""
    validated_chunks = validate_chunks(chunks)
    if not isinstance(metadata, dict):
        raise ValueError("Les métadonnées de l'index doivent être un objet JSON.")

    embedding_meta = metadata.get("embedding")
    if not isinstance(embedding_meta, dict):
        raise ValueError("Métadonnées d'embedding absentes ou invalides.")
    if embedding_meta.get("model_id") != MODEL_ID:
        raise ValueError(
            f"Modèle d'index incompatible : {embedding_meta.get('model_id')!r}; "
            f"attendu {MODEL_ID!r}."
        )
    if embedding_meta.get("model_revision") != MODEL_REVISION:
        raise ValueError(
            f"Révision du modèle incompatible : {embedding_meta.get('model_revision')!r}; "
            f"attendu {MODEL_REVISION!r}."
        )
    if embedding_meta.get("dimension") != expected_dimension:
        raise ValueError(
            f"Dimension déclarée incompatible : {embedding_meta.get('dimension')}; "
            f"attendu {expected_dimension}."
        )
    if embedding_meta.get("normalized_l2") is not True:
        raise ValueError("L'index doit utiliser des vecteurs normalisés en norme L2.")
    configured_prefix = embedding_meta.get("query_prefix_for_phase_5")
    if configured_prefix is not None and configured_prefix != QUERY_PREFIX:
        raise ValueError(
            f"Préfixe de requête incompatible : {configured_prefix!r}; "
            f"attendu {QUERY_PREFIX!r}."
        )

    index_meta = metadata.get("index")
    if not isinstance(index_meta, dict) or index_meta.get("type") != "IndexFlatIP":
        raise ValueError("Type d'index incompatible : IndexFlatIP requis.")

    input_meta = metadata.get("input")
    if not isinstance(input_meta, dict):
        raise ValueError("Métadonnées d'entrée absentes ou invalides.")
    if expected_chunks_sha256 is not None and input_meta.get("sha256") != expected_chunks_sha256:
        raise ValueError(
            "Le fichier de chunks ne correspond pas à l'empreinte SHA-256 de l'index. "
            "Reconstruire l'index avec src/build_index.py."
        )

    vector_to_chunk_id = metadata.get("vector_to_chunk_id")
    if not isinstance(vector_to_chunk_id, list) or not vector_to_chunk_id:
        raise ValueError("Mapping vector_to_chunk_id absent ou vide.")
    if any(not isinstance(cid, str) or not cid.strip() for cid in vector_to_chunk_id):
        raise ValueError("vector_to_chunk_id contient un identifiant invalide.")
    if len(set(vector_to_chunk_id)) != len(vector_to_chunk_id):
        raise ValueError("vector_to_chunk_id contient des identifiants dupliqués.")

    expected_ids = [chunk["id"] for chunk in validated_chunks]
    if vector_to_chunk_id != expected_ids:
        raise ValueError(
            "Le mapping vector_to_chunk_id ne correspond pas aux chunks chargés."
        )

    if index_dimension != expected_dimension:
        raise ValueError(
            f"Dimension FAISS incorrecte : {index_dimension}; attendu {expected_dimension}."
        )
    if index_ntotal != len(vector_to_chunk_id):
        raise ValueError(
            f"Nombre de vecteurs FAISS ({index_ntotal}) différent du mapping "
            f"({len(vector_to_chunk_id)})."
        )

    return vector_to_chunk_id


def search_index(
    query_vector: np.ndarray,
    index: Any,
    chunks: list[dict[str, Any]],
    vector_to_chunk_id: list[str],
    top_k: int = DEFAULT_TOP_K,
    expected_dimension: int = EMBEDDING_DIMENSION,
) -> list[dict[str, Any]]:
    """Search the FAISS index and return ranked chunks with provenance and scores."""
    validated_chunks = validate_chunks(chunks)
    validated_k = validate_top_k(top_k, total_chunks=len(validated_chunks))
    validated_query = validate_embeddings(
        query_vector, expected_rows=1, expected_dimension=expected_dimension
    )
    if len(vector_to_chunk_id) != len(validated_chunks):
        raise ValueError(
            "La longueur de vector_to_chunk_id ne correspond pas au nombre de chunks."
        )

    chunks_by_id = {chunk["id"]: chunk for chunk in validated_chunks}
    if any(cid not in chunks_by_id for cid in vector_to_chunk_id):
        raise ValueError("vector_to_chunk_id référence un chunk introuvable.")

    scores, indices = index.search(validated_query, validated_k)
    scores_arr = np.asarray(scores, dtype=np.float32)
    indices_arr = np.asarray(indices, dtype=np.int64)
    if scores_arr.shape != (1, validated_k) or indices_arr.shape != (1, validated_k):
        raise RuntimeError(
            f"Forme de sortie FAISS inattendue : scores={scores_arr.shape}, "
            f"indices={indices_arr.shape}; attendu (1, {validated_k})."
        )
    if not np.isfinite(scores_arr).all():
        raise RuntimeError("FAISS a retourné un score NaN ou infini.")

    results: list[dict[str, Any]] = []
    for rank, (score, vector_pos) in enumerate(
        zip(scores_arr[0].tolist(), indices_arr[0].tolist()), start=1
    ):
        if vector_pos < 0 or vector_pos >= len(vector_to_chunk_id):
            raise RuntimeError(f"Indice de vecteur FAISS hors limites : {vector_pos}")
        chunk_id = vector_to_chunk_id[vector_pos]
        chunk = chunks_by_id[chunk_id]
        meta = dict(chunk.get("metadata", {}))
        results.append(
            {
                "rank": rank,
                "score": round(float(score), 6),
                "chunk_id": chunk_id,
                "section_number": chunk["section_number"],
                "title": chunk["title"],
                "content": chunk["content"],
                "pages": list(meta.get("pages", [])),
                "metadata": meta,
            }
        )
    return results


def retrieve_for_query(
    query: str,
    model: Any,
    index: Any,
    chunks: list[dict[str, Any]],
    vector_to_chunk_id: list[str],
    top_k: int = DEFAULT_TOP_K,
    tokenizer: Any | None = None,
    max_sequence_tokens: int = MAX_SEQUENCE_TOKENS,
    expected_dimension: int = EMBEDDING_DIMENSION,
) -> dict[str, Any]:
    """Validate, encode, and run dense top-k retrieval for a single question."""
    cleaned_query = validate_query(query)
    validated_chunks = validate_chunks(chunks)
    validated_k = validate_top_k(top_k, total_chunks=len(validated_chunks))
    token_count: int | None = None
    if tokenizer is not None:
        token_count = validate_query_length(
            cleaned_query, tokenizer, max_sequence_tokens=max_sequence_tokens
        )
    query_vector = encode_query(
        cleaned_query, model, expected_dimension=expected_dimension
    )
    results = search_index(
        query_vector=query_vector,
        index=index,
        chunks=validated_chunks,
        vector_to_chunk_id=vector_to_chunk_id,
        top_k=validated_k,
        expected_dimension=expected_dimension,
    )
    payload: dict[str, Any] = {
        "query": cleaned_query,
        "formatted_query": format_query(cleaned_query),
        "top_k": validated_k,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "results": results,
    }
    if token_count is not None:
        payload["query_tokens"] = token_count
    return payload


def load_artifacts(
    chunks_path: Path,
    index_path: Path,
    metadata_path: Path,
    faiss_module: Any,
) -> tuple[list[dict[str, Any]], Any, dict[str, Any], list[str]]:
    """Load and cross-validate chunks, FAISS index, and index metadata."""
    if not chunks_path.is_file():
        raise FileNotFoundError(f"Fichier de chunks introuvable : {chunks_path}")
    if not index_path.is_file():
        raise FileNotFoundError(f"Fichier d'index FAISS introuvable : {index_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Fichier de métadonnées introuvable : {metadata_path}")

    with chunks_path.open("r", encoding="utf-8") as file:
        chunks_payload = json.load(file)
    chunks = validate_chunks(
        chunks_payload.get("chunks") if isinstance(chunks_payload, dict) else None
    )

    with metadata_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    index = faiss_module.read_index(str(index_path))
    vector_to_chunk_id = validate_index_metadata(
        metadata=metadata,
        chunks=chunks,
        index_ntotal=int(index.ntotal),
        index_dimension=int(index.d),
        expected_chunks_sha256=sha256_file(chunks_path),
        expected_dimension=EMBEDDING_DIMENSION,
    )
    return chunks, index, metadata, vector_to_chunk_id


def load_embedding_model(
    sentence_transformer_cls: Any,
    model_id: str = MODEL_ID,
    revision: str = MODEL_REVISION,
    device: str = DEVICE,
    expected_dimension: int = EMBEDDING_DIMENSION,
    expected_max_tokens: int = MAX_SEQUENCE_TOKENS,
) -> Any:
    """Load the pinned embedding model from local cache first, downloading only if absent."""
    try:
        model = sentence_transformer_cls(
            model_id,
            revision=revision,
            device=device,
            local_files_only=True,
        )
    except OSError:
        model = sentence_transformer_cls(
            model_id,
            revision=revision,
            device=device,
            local_files_only=False,
        )

    actual_dimension = model.get_embedding_dimension()
    if actual_dimension != expected_dimension:
        raise RuntimeError(
            f"Dimension du modèle inattendue : {actual_dimension}; "
            f"attendu {expected_dimension}."
        )
    if model.max_seq_length != expected_max_tokens:
        raise RuntimeError(
            f"Limite de tokens inattendue : {model.max_seq_length}; "
            f"attendu {expected_max_tokens}."
        )
    return model


def format_console_report(payload: dict[str, Any]) -> str:
    """Format retrieval output for human inspection in the terminal."""
    lines = [
        f"Question : {payload['query']}",
        f"Requête E5 : {payload['formatted_query']}",
        f"Top-k : {payload['top_k']}",
        "=" * 72,
    ]
    for item in payload["results"]:
        pages = ", ".join(str(p) for p in item["pages"]) if item["pages"] else "n/a"
        part = item["metadata"].get("part")
        part_suffix = f" (partie {part})" if part else ""
        lines.append(
            f"[{item['rank']}] score={item['score']:.4f} | id={item['chunk_id']} | "
            f"article {item['section_number']} — {item['title']}{part_suffix} | "
            f"pages PDF : {pages}"
        )
        lines.append(item["content"])
        lines.append("-" * 72)
    return "\n".join(lines)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Recherche dense top-k dans l'index FAISS du règlement UM8"
    )
    parser.add_argument("question", nargs="?", help="Question en langage naturel")
    parser.add_argument("--query", "-q", help="Question en langage naturel (alternative)")
    parser.add_argument(
        "--top-k", "-k", type=int, default=DEFAULT_TOP_K, help="Nombre de chunks à retourner"
    )
    parser.add_argument("--chunks", default=DEFAULT_CHUNKS_PATH, help="JSON des chunks")
    parser.add_argument("--index", default=DEFAULT_INDEX_PATH, help="Fichier d'index FAISS")
    parser.add_argument(
        "--metadata", default=DEFAULT_METADATA_PATH, help="Métadonnées JSON de l'index"
    )
    parser.add_argument(
        "--json", action="store_true", help="Afficher le résultat complet au format JSON"
    )
    parser.add_argument(
        "--output", "-o", help="Sauvegarder le résultat JSON complet dans un fichier"
    )
    args = parser.parse_args()

    if args.question is not None and args.query is not None:
        parser.error("Fournir la question soit en argument positionnel, soit via --query.")
    raw_query = args.query if args.query is not None else args.question
    try:
        cleaned_query = validate_query(raw_query)
        validate_top_k(args.top_k)
    except ValueError as error:
        parser.error(str(error))

    project_root = Path(__file__).resolve().parents[1]
    os.environ.setdefault("HF_HOME", str(project_root / ".cache" / "huggingface"))

    try:
        import faiss
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        print(
            "Dépendances manquantes. Installer requirements.txt dans l'environnement actif.",
            file=sys.stderr,
        )
        raise SystemExit(1) from error

    try:
        chunks, index, _, vector_to_chunk_id = load_artifacts(
            chunks_path=Path(args.chunks),
            index_path=Path(args.index),
            metadata_path=Path(args.metadata),
            faiss_module=faiss,
        )
        validate_top_k(args.top_k, total_chunks=len(chunks))
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    model = load_embedding_model(SentenceTransformer)

    try:
        payload = retrieve_for_query(
            query=cleaned_query,
            model=model,
            index=index,
            chunks=chunks,
            vector_to_chunk_id=vector_to_chunk_id,
            top_k=args.top_k,
            tokenizer=model[0].tokenizer,
            max_sequence_tokens=model.max_seq_length,
            expected_dimension=EMBEDDING_DIMENSION,
        )
    except ValueError as error:
        parser.error(str(error))

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8", newline="\n") as file:
            json.dump(payload, file, indent=2, ensure_ascii=False)
            file.write("\n")

    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(format_console_report(payload))


if __name__ == "__main__":
    main()
