FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    && groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app \
        --create-home --home-dir /home/app --shell /usr/sbin/nologin app \
    && mkdir -p /app/reports /var/lib/ai-business-anomaly-agent \
    && chown -R app:app /app /var/lib/ai-business-anomaly-agent /home/app

COPY --chown=app:app . .

USER app

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; from src.database import database_is_healthy; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3).read(); raise SystemExit(0 if database_is_healthy() else 1)"

CMD ["streamlit", "run", "dashboard.py", "--server.address=0.0.0.0", "--server.port=8501"]
