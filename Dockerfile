# image de l'api rag um8 (cpu uniquement)
# build : docker build -t rag-um8 .
# run   : docker run --rm -p 8000:8000 --env-file .env rag-um8
FROM python:3.14-slim

# relie l'image publiee sur ghcr.io au depot github
LABEL org.opencontainers.image.source="https://github.com/mohammedaminerabih/rag-urbanisme-bordeaux" \
      org.opencontainers.image.description="API RAG sur le reglement d'urbanisme UM8 de Bordeaux Metropole"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/.cache/huggingface \
    PYTHONPATH=/app/src

# torch cpu d'abord : la version par defaut embarque cuda (plusieurs Go inutiles ici)
RUN pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

# utilisateur non root : un conteneur compromis n'a pas les droits root
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /app && chown appuser:appuser /app
USER appuser
WORKDIR /app

# telecharge le modele e5 a la revision figee pendant le build :
# le conteneur demarre ensuite sans reseau vers hugging face
COPY --chown=appuser:appuser src/embedding_config.py src/embedding_config.py
RUN python -c "from sentence_transformers import SentenceTransformer; \
from embedding_config import MODEL_ID, MODEL_REVISION; \
SentenceTransformer(MODEL_ID, revision=MODEL_REVISION, device='cpu')"

COPY --chown=appuser:appuser src/ src/
COPY --chown=appuser:appuser data/chunked/ data/chunked/
COPY --chown=appuser:appuser data/index/ data/index/

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"

CMD ["uvicorn", "api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
