FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends fonts-dejavu-core sqlite3 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 --shell /usr/sbin/nologin appuser

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN mkdir -p /app/data/cards && chown -R appuser:appuser /app

COPY --chown=appuser:appuser src/ ./src/

USER appuser

HEALTHCHECK --interval=5m --timeout=10s --start-period=1m --retries=3 \
    CMD find /app/data/heartbeat.txt -mmin -15 | grep -q . || exit 1

CMD ["python", "-m", "src.main"]
