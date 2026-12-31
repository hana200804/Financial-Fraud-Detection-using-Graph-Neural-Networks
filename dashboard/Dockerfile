FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_CLIENT_TOOLBAR_MODE=viewer \
    FINGUARD_API_URL=http://localhost:8000

WORKDIR /app

RUN --mount=type=bind,source=constraints.txt,target=/app/constraints.txt \
    pip install --no-cache-dir -c constraints.txt streamlit plotly networkx httpx \
    && useradd --create-home --shell /bin/bash appuser

COPY --chown=appuser:appuser dashboard/app.py dashboard/client.py dashboard/charts.py dashboard/casework.py ./

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3)" || exit 1

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
