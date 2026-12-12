FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000

WORKDIR /app

# Dependencies first: Docker caches this layer until pyproject.toml changes.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[serve,ui,gemini,pdf]"

COPY sample ./sample
COPY ui ./ui
COPY eval ./eval
COPY scripts ./scripts

# Never run as root inside the container.
RUN useradd --create-home --uid 10001 app && mkdir -p /app/data && chown -R app /app/data
USER app

EXPOSE 8000
CMD ["sh", "-c", "uvicorn agentic_enterprise_rag.api:app_factory --factory --host 0.0.0.0 --port ${PORT}"]