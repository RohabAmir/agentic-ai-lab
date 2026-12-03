# agentic-ai-lab API. Offline by default; pass ANTHROPIC_API_KEY to use Claude.
#   docker build -t agentic-ai-lab .
#   docker run -p 8000:8000 -v ailab-data:/data agentic-ai-lab  # offline demo, data kept in a volume
#   docker run -p 8000:8000 -e ANTHROPIC_API_KEY agentic-ai-lab  # with Claude
ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    AILAB_HOST=0.0.0.0 \
    AILAB_PORT=8000 \
    AILAB_SEED_DIR=/app/data/kb \
    AILAB_DATA_DIR=/data

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
# Optional extra CA (for builds behind a TLS-inspecting proxy), passed as a build secret
# so it is never stored in an image layer:  --secret id=ca_bundle,src=/path/to/ca.crt
RUN --mount=type=secret,id=ca_bundle,required=false \
    if [ -f /run/secrets/ca_bundle ]; then export PIP_CERT=/run/secrets/ca_bundle; fi && \
    pip install ".[api]"
COPY examples/data/eval_v2/corpus ./data/kb

RUN useradd --create-home --uid 1000 app && mkdir /data && chown app:app /data
USER app
# Documents and the index live here; mount a volume to keep them across container restarts.
VOLUME /data

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["ailab-api"]
