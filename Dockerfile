FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    TANKER_DATA_DIR=/data \
    TANKER_DB_PATH=/data/tanker_ledger.sqlite3

WORKDIR /app

COPY pyproject.toml requirements.txt ./
COPY config ./config
COPY src ./src
COPY tests ./tests
COPY docs ./docs

RUN mkdir -p /data

EXPOSE 8000

CMD ["python3", "-m", "tanker_backhaul.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
