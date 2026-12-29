FROM python:3.12-slim

ARG EXTRAS=api
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home finguard
COPY pyproject.toml ./
COPY src/ ./src/
RUN case ",${EXTRAS}," in \
        *,graph,*) pip install --no-cache-dir "torch>=2.6,<2.15" \
            --index-url https://download.pytorch.org/whl/cpu ;; \
    esac \
    && pip install --no-cache-dir ".[${EXTRAS}]"

USER finguard
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health', timeout=3).close()"]
CMD ["uvicorn", "finguard.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
