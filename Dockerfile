# agentic-ai-lab API. Answers offline by default; pass ANTHROPIC_API_KEY to use Claude.
#   docker build -t agentic-ai-lab .
#   docker run -p 8000:8000 -v ailab-data:/data agentic-ai-lab                       # offline answers
#   docker run -p 8000:8000 -v ailab-data:/data -e ANTHROPIC_API_KEY agentic-ai-lab   # with Claude
#
# Retrieval uses the MiniLM embedding model, downloaded at build time so the container
# starts without network access. For a much smaller image with the hashing baseline
# (which falls for decoy documents - see the README's retrieval eval):
#   docker build --build-arg EMBEDDER=hashing -t agentic-ai-lab:slim .
ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}

ARG EMBEDDER=sentence-transformers/all-MiniLM-L6-v2
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    AILAB_HOST=0.0.0.0 \
    AILAB_PORT=8000 \
    AILAB_SEED_DIR=/app/data/kb \
    AILAB_DATA_DIR=/data \
    AILAB_EMBEDDER=${EMBEDDER} \
    HF_HOME=/app/models \
    HF_HUB_DISABLE_TELEMETRY=1

WORKDIR /app

# An optional extra CA (for builds behind a TLS-inspecting proxy) can be passed as a build
# secret, so it is never stored in an image layer:  --secret id=ca_bundle,src=/path/to/ca.crt

# CPU-only PyTorch: the default wheel bundles GPU libraries this service never uses.
RUN --mount=type=secret,id=ca_bundle,required=false \
    if [ -f /run/secrets/ca_bundle ]; then export PIP_CERT=/run/secrets/ca_bundle; fi && \
    if [ "$EMBEDDER" != "hashing" ]; then \
      pip install torch --index-url https://download.pytorch.org/whl/cpu; \
    fi

COPY pyproject.toml README.md ./
COPY src ./src
RUN --mount=type=secret,id=ca_bundle,required=false \
    if [ -f /run/secrets/ca_bundle ]; then export PIP_CERT=/run/secrets/ca_bundle; fi && \
    if [ "$EMBEDDER" = "hashing" ]; then pip install ".[api]"; else pip install ".[api,neural]"; fi

# Download the model now, then forbid downloads at runtime: startup can't hang on the network.
RUN --mount=type=secret,id=ca_bundle,required=false \
    if [ -f /run/secrets/ca_bundle ]; then \
      export REQUESTS_CA_BUNDLE=/run/secrets/ca_bundle SSL_CERT_FILE=/run/secrets/ca_bundle HF_HUB_DISABLE_XET=1; \
    fi && \
    if [ "$EMBEDDER" != "hashing" ]; then \
      python -c "import sys; from sentence_transformers import SentenceTransformer; SentenceTransformer(sys.argv[1])" "$EMBEDDER"; \
    fi
ENV HF_HUB_OFFLINE=1

COPY examples/data/eval_v2/corpus ./data/kb

RUN useradd --create-home --uid 1000 app && mkdir /data && chown app:app /data
USER app
# Documents and the index live here; mount a volume to keep them across container restarts.
VOLUME /data

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["ailab-api"]
