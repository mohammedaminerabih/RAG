# Bordeaux PLUi RAG — UM8 Written Regulations

[![CI](https://github.com/mohammedaminerabih/rag-urbanisme-bordeaux/actions/workflows/ci.yml/badge.svg)](https://github.com/mohammedaminerabih/rag-urbanisme-bordeaux/actions/workflows/ci.yml)

A document-retrieval and grounded question-answering project based on the written regulations for Zone UM8 in the Bordeaux Métropole local urban plan (PLUi). This is a research prototype, **not** a tool for determining whether a property or project complies with planning rules.

## Current status

Phases 0–10 are complete. The project can identify the UM8 pages in the source PDF, extract and chunk the written regulations, create embeddings, build a local FAISS index, retrieve passages using both dense and BM25 lexical search, evaluate retrieval quality on disjoint development and frozen test sets, fuse rankings via Reciprocal Rank Fusion (RRF), and generate source-grounded answers with citation validation and abstention safeguards. The pipeline is served by a tested FastAPI REST API and runs end to end with a local open-weight LLM (Qwen3 8B via Ollama). On the 20 answerable questions of the frozen test set, a manual review graded **18 answers correct, 1 partial and 0 wrong**; the 20th was blocked by the citation validator. 4 of the 5 out-of-scope questions were refused. The Docker image is built and smoke-tested on every push by GitHub Actions.

- The UM8 body spans physical PDF pages **303–340**: 38 pages. The PDF page number is not the same as the printed page number inside the document.
- Extraction found 98 sections, including 13 empty sections that were skipped, and produced **130 chunks**. Chunk lengths range from 62 to 1,500 characters; the median is 947.5.
- **171 automated tests pass** across boundary detection, extraction, chunking, index validation, dense retrieval, BM25 Okapi, hybrid RRF fusion, evaluation metrics, grounded generation, citation validation, abstention safeguards, the faithfulness audit, and the REST API.
- The tables on PDF pages 322 and 324 were visually reviewed. Text extraction does not reliably preserve their row/column relationships, so questions that depend on those relationships are excluded from the evaluation sets and enforced by automated checks.
- pypdf is selected explicitly on pages 324, 327, and 328. On pages 327–328 it preserves the `HF`/`HT` height markers better than pdfplumber.
- The local dense index contains **130 normalized 384-dimensional vectors**, built with the pinned `intfloat/multilingual-e5-small` model and FAISS `IndexFlatIP`. The longest passage is 464/512 model tokens
- Query-time dense retrieval (`src/retrieve.py`) verifies index-to-corpus SHA-256 provenance, encodes questions with the E5 `query:` prefix, checks the 512-token limit without silent truncation, and returns ranked chunks with cosine similarity scores, article metadata, and PDF page numbers.
- **Hybrid Retrieval Comparison (Phase 7, `src/compare_retrieval.py`):**
  - Evaluated Dense, BM25 Okapi, and Hybrid (Dense + BM25 RRF, $k=60$) side-by-side on the development set (`data/evaluation/um8_dev_questions.json`).
  - **Chunk Recall@1:** jumps from **75.00% (6/8)** to **87.50% (7/8)** (+12.5 points).
  - **Chunk Recall@3:** reaches **100.00% (8/8)** (up from 87.50%).
  - **Chunk MRR:** improves from **0.8229** to **0.9167** (+9.38 points).
  - **Question-level impact:** 2 queries improved (`DEV-04` bike parking distance < 100m moved from #4 to #3; `DEV-05` EPT usages moved from #3 to #1), **0 queries degraded**, 6 queries remained top-1.
  - **Architectural Decision:** **Hybrid RRF is officially retained** over dense-alone retrieval.
- **Final evaluation on the frozen test set (`src/evaluate_test_final.py`):** the method retained on the dev set was measured once on the 25 frozen test questions (20 answerable). The script refuses to run if the method choice was not recorded on the dev set first.

  | Method | Recall@1 | Recall@3 | MRR |
  |---|---|---|---|
  | Dense (E5 + FAISS) | 90% (18/20) | 100% | 0.950 |
  | BM25 | 95% (19/20) | 100% | 0.975 |
  | **Hybrid RRF (retained)** | **95% (19/20)** | **100%** | **0.975** |

  The hybrid fixes `TEST-16` (rank 2 → 1) but not `TEST-05` (rank 2). On 20 questions, one question is worth 5 points: hybrid and BM25 are tied, and the gain over dense is a single question. This confirms the dev choice without proving that hybrid beats BM25.

## Pipeline

```text
Official written-regulation PDF
        ↓
Page detection and extraction checks (pypdf + pdfplumber)
        ↓
Article-aware chunks with source pages and stable IDs
        ↓
E5 passage embeddings → exact FAISS index   +   BM25 Okapi inverted index
        ↓                                                    ↓
Dense top-k question retrieval                       BM25 lexical retrieval
        ↘                                                    ↙
         Reciprocal Rank Fusion (RRF) Hybrid Retrieval
                                ↓
        Retrieval evaluation (Recall@k, MRR, dev comparison)
                                ↓
        Cited answers with validation → citation audit → API / Docker
```

The pipeline is implemented directly in Python, without LangChain or LlamaIndex. The PDF, local model cache, virtual environment, and generated `data/index/` directory are ignored by Git. The index and its metadata are recreated locally by `src/build_index.py`.

## Key files

```text
data/
  243300316_reglement_20260505.pdf  # Local source PDF; ignored by Git
  extracted/                        # Extraction outputs and comparison reports
  chunked/um8_chunks.json           # 130 chunks used to build the index
  evaluation/                       # Disjoint dev (10) and frozen test (25) question sets
  index/                            # Local FAISS index + metadata; ignored by Git
results/                            # Saved JSON evaluation reports (Recall@k, MRR, comparison)
src/
  find_boundaries.py                # Detect physical PDF pages for a zone
  extract_um8.py                    # Extract and compare PDF text
  chunk_um8.py                      # Parse articles and create chunks
  embedding_config.py               # Pinned embedding model and evaluation configuration
  build_index.py                    # Embed chunks and build/save the FAISS index
  retrieve.py                       # Query the FAISS index and return top-k chunks
  bm25.py                           # French-tailored BM25 Okapi lexical retriever
  hybrid_retrieval.py               # Hybrid retriever combining Dense FAISS and BM25 with RRF
  compare_retrieval.py              # Side-by-side Dense vs BM25 vs Hybrid comparison on dev set
  evaluate_retrieval.py             # Evaluate retrieval (Recall@k, MRR) on dev/test splits
  evaluate_test_final.py            # One-shot dense/BM25/hybrid evaluation on the frozen test set
  prompt_template.py                # Strict source-only answer prompt
  llm_client.py                     # Mock and OpenAI-compatible LLM clients
  citation_validator.py             # Citation and abstention validation
  generate_answer.py                # Grounded-answer CLI with fail-closed citations
  audit_generation.py               # Phase 9 faithfulness audit: metrics + manual review sheet
  api.py                            # FastAPI service: GET /health, POST /ask
tests/                              # 171 automated tests for the implemented pipeline
Dockerfile                          # CPU image with the pinned E5 model baked in
requirements.txt
SOURCES.MANIFEST                    # Source URL, version, and checksum
```

## Reproduce the current pipeline (PowerShell)

The source PDF is intentionally not committed because it is about 147 MB. Download only the written-regulation document, not the full archive:

```powershell
New-Item -ItemType Directory -Force data | Out-Null
Invoke-WebRequest `
  -Uri "https://www.geoportail-urbanisme.gouv.fr/api/document/0b6c6621184959caf3fa5b684f929657/files/243300316_reglement_20260505.pdf" `
  -OutFile "data/243300316_reglement_20260505.pdf"
Get-FileHash data/243300316_reglement_20260505.pdf -Algorithm SHA256
```

Compare the checksum with `SOURCES.MANIFEST`, then install and run the pipeline:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q -p no:cacheprovider
python src/extract_um8.py
python src/chunk_um8.py
python src/build_index.py
python src/retrieve.py "Quelles sont les occupations et utilisations du sol interdites dans la zone UM8 ?" --top-k 5
python src/compare_retrieval.py
python src/evaluate_retrieval.py
python src/generate_answer.py "Quelle est la hauteur maximale des constructions en zone UM8 ?" --mock
```

`extract_um8.py` detects the zone boundaries automatically. `find_boundaries.py` can also be run independently to inspect the detected page range. If specifying extraction pages manually, both `--start` and `--end` are required.

The first index build downloads the pinned embedding model into `.cache/huggingface/`; this public model does not require an LLM API key. Passage vectors use the E5 `passage:` prefix, and `retrieve.py` encodes questions with the corresponding `query:` prefix (use `--json` or `--output` for machine-readable output). `compare_retrieval.py` runs the Phase 7 Dense vs BM25 vs Hybrid benchmark on the development set and outputs a detailed comparison report.

## Grounded answer generation

`src/generate_answer.py` retrieves with the retained hybrid method, removes the unvalidated table pages 322 and 324, provides only the remaining passages to an LLM, and validates every returned citation. An answer is returned only when all its citations match a retrieved article and PDF page. Otherwise the result is `rejected` and the user sees an abstention instead of an unsupported answer. Questions requiring a zoning plan, annex (including PPRI/PEB), or parcel-specific compliance are stopped by an application-level scope guard before retrieval or any LLM call.

Use `--mock` for a fully offline smoke test. For an OpenAI-compatible endpoint, copy `.env.example` to `.env`, set `LLM_PROVIDER`, `LLM_API_KEY`, `LLM_MODEL`, and optionally `LLM_BASE_URL`; `.env` is ignored by Git. The API client is intentionally not exercised by the test suite, so no key or network access is required for verification.

### Local LLM (free, offline): Ollama

The client speaks the OpenAI chat-completions format, which Ollama also exposes, so a local model needs no code change. Install Ollama, run `ollama pull qwen3:8b`, then set in `.env`:

```
LLM_PROVIDER=ollama
LLM_API_KEY=ollama
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=qwen3:8b
LLM_TIMEOUT=300
LLM_MAX_TOKENS=6000
LLM_REASONING_EFFORT=high
```

`LLM_REASONING_EFFORT=high` keeps Qwen3's reasoning on (about 11 s per question), which the audit below showed to be more reliable; `none` turns it off (about 4 s per question). `LLM_API_KEY` is required by the client but ignored by Ollama. From inside a Docker container, use `http://host.docker.internal:11434/v1`. No document text leaves the machine.

### Known issue: a valid citation does not mean a complete answer

The first run with a real model (Qwen3 8B, before any prompt tuning) exposed two problems that the mock client could not reveal:

1. **Empty answers.** Qwen3 is a reasoning model: its hidden reasoning counted against `LLM_MAX_TOKENS` (800), so the visible answer came back empty. Fix: `LLM_REASONING_EFFORT=none` disables the reasoning, and a truncated response now raises an explicit error asking to raise `LLM_MAX_TOKENS`.
2. **Incomplete answers pass validation.** For *"Quelle est la hauteur maximale des clôtures en zone UM8 ?"* the model answered *"2 m au-delà d'une marge de recul de 3 m minimum [Article 2.4.2.2, p. 331]"*. The citation is correct and verified (1/1), and nothing is invented, but the answer omits the other case of the same article: on the public domain or in setback margins, a solid wall is limited to 1.20 m and an open-work fence to 1.60 m in total. Both cases were in the passages given to the model.

The citation validator checks that each citation matches a retrieved article and page; it cannot check that the answer covers everything the sources say. Measuring that requires the faithfulness audit (phase 9): automatic status and citation metrics on the frozen test set, plus a manual review of each answer as correct, partial, or wrong.

## Answer faithfulness audit (phase 9)

`src/audit_generation.py` runs the full pipeline (retrieval + LLM) on an evaluation set, computes automatic metrics, and writes a review sheet showing each question, the system's answer, the expected answer and the source text side by side. Each displayed answer to an answerable question is then graded by hand as **correct**, **partial** (right but incomplete or ambiguous) or **wrong**.

```powershell
python src/audit_generation.py --split dev --label v2              # run + review sheet
python src/audit_generation.py --split dev --label v2 --score      # after filling the CSV
```

The protocol mirrors the retrieval evaluation: **the prompt and the LLM configuration were tuned on the dev set only**, and the retained configuration was run **once** on the frozen test set. Results are versioned by configuration in `results/` (`um8_<split>_generation_audit_<label>.json`, `..._review_<label>.md`, `..._grades_<label>.csv`). The first set (dev v1) was graded by the author, who defined the grading rubric; later sets were pre-graded with that rubric and each grade was validated by the author.

**Development set (8 answerable questions), model Qwen3 8B:**

| Configuration | Correct | Partial | Wrong | Mean latency |
|---|---|---|---|---|
| v1: initial prompt ("be brief") | 6 | 1 | 1 | 3.4 s |
| v2: complete answers, distinguish the cases of an article | 7 | 0 | 1 | 3.6 s |
| **v2 + model reasoning (retained)** | **7** | **1** | **0** | 9.0 s |

Without reasoning, the model kept applying the fence-height rule for side boundaries (2 m) to the public domain (1.20 m solid wall / 1.60 m in total), even with the passage ranked first in its context. Reasoning removed the only wrong answer. For a regulatory assistant a wrong answer is worse than an incomplete one, so the 2.5× latency was accepted.

**Frozen test set (25 questions), retained configuration, single run:**

| Measure | Result |
|---|---|
| Answerable questions: displayed answers | 19 / 20 |
| Manual review of the 19 answers | **18 correct, 1 partial, 0 wrong** |
| Answerable questions: rejected by the citation validator | 1 (TEST-19: right content, but one citation pointed to page 336 instead of 335) |
| Expected passage given to the model | 20 / 20 |
| Citations verified | 33 / 34 (97%) |
| Out-of-scope questions refused | 4 / 5 (3 by the scope guard, 1 by the model itself) |
| Mean latency | 10.9 s |

Bugs found and fixed on the dev set during the audit:

- **False abstention.** A correct answer quoting an exception ("unless a greater height is set by the zoning plan") was classified as an abstention because it contained "plan de zonage". Topic words (zoning plan, PPRI, PEB…) now count as an abstention only when the answer cites no article.
- **Over-strict citation parsing.** With reasoning on, correct answers were rejected because citations were written `[Article 1.2, p. 305, 306]` or `(Article 2.1.4, p. 321)`. These formats are now parsed; verification is unchanged, every cited page must still belong to a retrieved passage.

Limitations, documented rather than fixed on the test set:

- **TEST-22** (out of scope) is counted as answered: the model said the threshold is set by the zoning plan and that the excerpts give no value, which is a refusal in substance and invents nothing, but it did not use the `[ABSTENTION]` tag. It is a side effect of the false-abstention fix above; a stricter instruction to always use the tag, or a dedicated classifier, should be designed and measured on the dev set.
- The sets are small: on 20 questions, one question is worth 5 points. The two out-of-scope dev questions are both caught by the scope guard, so the model's own abstention is only exercised on the test set.
- The grader is the author, not an independent legal expert.

## REST API (FastAPI + Docker)

`src/api.py` exposes the same pipeline as `generate_answer.py`. The FAISS index, chunks and E5 model are loaded once at startup, not per request.

| Endpoint | Description |
|---|---|
| `GET /health` | Service status, number of indexed chunks, active LLM client |
| `POST /ask` | `{"question": "...", "top_k": 5, "mode": "hybrid"}` → answer, status (`answered` / `abstained` / `rejected`), verified citation count, sources |
| `GET /docs` | Interactive OpenAPI documentation generated by FastAPI |

Requests are validated by Pydantic (question 1–1,000 characters, `top_k` 1–10, `mode` in `hybrid` / `dense` / `bm25`); invalid input returns `422`. LLM provider failures return `502` without exposing internal details. The tests replace the retriever and the LLM with fakes, so they need neither the model nor the network.

Run locally:

```powershell
$env:LLM_PROVIDER = "mock"
.\.venv\Scripts\python -m uvicorn api:app --app-dir src --port 8000
# then open http://localhost:8000/docs
```

Run the published image (built and tested by CI on every push to `main`, then pushed to the GitHub Container Registry):

```powershell
docker pull ghcr.io/mohammedaminerabih/rag-um8:latest
docker run --rm -p 8000:8000 -e LLM_PROVIDER=mock ghcr.io/mohammedaminerabih/rag-um8:latest
# with a local Ollama instead of the mock LLM:
docker run --rm -p 8000:8000 --env-file .env -e LLM_BASE_URL=http://host.docker.internal:11434/v1 ghcr.io/mohammedaminerabih/rag-um8:latest
```

Each image is also tagged `sha-<commit>` so a given version of the code can be pulled exactly.

Or build it yourself (the index must exist in `data/index/`; the image downloads the pinned E5 revision at build time and runs as a non-root user):

```powershell
docker build -t rag-um8 .
docker run --rm -p 8000:8000 --env-file .env rag-um8
```

`.env` is excluded from the image by `.dockerignore`; secrets are passed only at run time.

## Code quality

Code is formatted and linted with [Ruff](https://docs.astral.sh/ruff/) (configuration in `ruff.toml`: 100-character lines; pycodestyle, pyflakes, import sorting, bugbear and pyupgrade rules). Development tools are kept out of the runtime image in `requirements-dev.txt`.

### Continuous integration

On every push, [GitHub Actions](.github/workflows/ci.yml) runs two jobs on Ubuntu:

1. **tests**: `ruff format --check`, `ruff check` and the full pytest suite;
2. **docker**: rebuilds the FAISS index from the versioned chunks, builds the image, starts the container with the mock LLM (no key, no network), then checks that `/health` responds, that `/ask` returns an answer with sources, that an empty question is rejected with HTTP 422, and that Docker's healthcheck reports `healthy`. On `main`, only an image that passed these checks is published to `ghcr.io/mohammedaminerabih/rag-um8`.

The container test uses the mock LLM because Ollama is not available on the CI runner; answer quality with the real model is measured by the faithfulness audit.

```powershell
pip install -r requirements-dev.txt
ruff format .
ruff check .
python -m pytest
```

## Corpus scope and limitations

The source is version 30 of the written, zone-by-zone regulations, published on 12 May 2026. The corpus does not include zoning maps, prescriptions, easements, appendices, or contextual planning documents. Article 1.1 includes definitions explicitly stated to be common across zones, but the project does not claim to cover every general PLUi rule.

Some clauses refer to absent maps, prescriptions, or appendices. Questions that depend on those materials must be excluded or answered with an abstention; the system must not infer the missing rule.

Extraction similarity is a lexical measure. It can reveal missing words, but it cannot validate a table's structure or legal meaning. The tables on pages 322 and 324 remain out of scope for questions requiring reliable cell relationships. Other tables must not be treated as validated merely because their lexical score is high.

## Project phases

**Completed:**

0. Scope and corpus definition
1. Source collection and provenance
2. PDF extraction and quality checks
3. Article parsing and chunking
4. Embeddings and local FAISS index
5. Dense question retrieval
6. Retrieval evaluation: about 10 development questions and a separate, frozen set of 20–30 questions; Recall@k and MRR
7. Compare dense retrieval with BM25-based hybrid retrieval on the development set; freeze the choice before final evaluation
8. Generate source-grounded answers with validated citations and abstention
9. Audit answer faithfulness, citation correctness, and abstentions
10. Deliver the FastAPI service in Docker, built and tested in continuous integration

Reranking is optional and will only be considered after retrieval has been measured. All planned phases are complete.
