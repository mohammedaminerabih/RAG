# Bordeaux PLUi RAG — UM8 Written Regulations

A document-retrieval and grounded question-answering project based on the written regulations for Zone UM8 in the Bordeaux Métropole local urban plan (PLUi). This is a research prototype, **not** a tool for determining whether a property or project complies with planning rules.

## Current status

Phases 0–8 are complete. The project can identify the UM8 pages in the source PDF, extract and chunk the written regulations, create embeddings, build a local FAISS index, retrieve passages using both dense and BM25 lexical search, evaluate retrieval quality on disjoint development and frozen test sets, fuse rankings via Reciprocal Rank Fusion (RRF), and generate source-grounded answers with citation validation and abstention safeguards. Citation auditing and the FastAPI service remain planned.

- The UM8 body spans physical PDF pages **303–340**: 38 pages. The PDF page number is not the same as the printed page number inside the document.
- Extraction found 98 sections, including 13 empty sections that were skipped, and produced **130 chunks**. Chunk lengths range from 62 to 1,500 characters; the median is 947.5.
- **136 automated tests pass** across boundary detection, extraction, chunking, index validation, dense retrieval, BM25 Okapi, hybrid RRF fusion, evaluation metrics, grounded generation, citation validation, and abstention safeguards.
- The tables on PDF pages 322 and 324 were visually reviewed. Text extraction does not reliably preserve their row/column relationships, so questions that depend on those relationships are excluded from the evaluation sets and enforced by automated checks.
- pypdf is selected explicitly on pages 324, 327, and 328. On pages 327–328 it preserves the `HF`/`HT` height markers better than pdfplumber.
- The local dense index contains **130 normalized 384-dimensional vectors**, built with the pinned `intfloat/multilingual-e5-small` model and FAISS `IndexFlatIP`. The longest passage is 464/512 model tokens.
- Query-time dense retrieval (`src/retrieve.py`) verifies index-to-corpus SHA-256 provenance, encodes questions with the E5 `query:` prefix, checks the 512-token limit without silent truncation, and returns ranked chunks with cosine similarity scores, article metadata, and PDF page numbers.
- **Hybrid Retrieval Comparison (Phase 7, `src/compare_retrieval.py`):**
  - Evaluated Dense, BM25 Okapi, and Hybrid (Dense + BM25 RRF, $k=60$) side-by-side on the development set (`data/evaluation/um8_dev_questions.json`).
  - **Chunk Recall@1:** jumps from **75.00% (6/8)** to **87.50% (7/8)** (+12.5 points).
  - **Chunk Recall@3:** reaches **100.00% (8/8)** (up from 87.50%).
  - **Chunk MRR:** improves from **0.8229** to **0.9167** (+9.38 points).
  - **Question-level impact:** 2 queries improved (`DEV-04` bike parking distance < 100m moved from #4 to #3; `DEV-05` EPT usages moved from #3 to #1), **0 queries degraded**, 6 queries remained top-1.
  - **Architectural Decision:** **Hybrid RRF is officially retained** over dense-alone retrieval.
- Detailed interview preparation and technical post-mortem guides are provided in `docs/interview_guide/`.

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
docs/
  interview_guide/                  # Complete technical guide, post-mortem, model rationale & Q&A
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
  prompt_template.py                # Strict source-only answer prompt
  llm_client.py                     # Mock and OpenAI-compatible LLM clients
  citation_validator.py             # Citation and abstention validation
  generate_answer.py                # Grounded-answer CLI with fail-closed citations
tests/                              # 136 automated tests for the implemented pipeline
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

**Planned:**

9. Audit answer faithfulness, citation correctness, and abstentions
10. Deliver a tested FastAPI service in Docker

Reranking is optional and will only be considered after retrieval has been measured. The project is currently at the end of phase 8; the planned phases are not implemented yet.
