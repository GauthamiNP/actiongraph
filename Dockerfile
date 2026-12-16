FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    ACTIONGRAPH_DB=/app/data/actiongraph.db PORT=8501

WORKDIR /app
COPY pyproject.toml requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY actiongraph ./actiongraph
COPY dashboard ./dashboard
COPY eval ./eval
COPY samples ./samples
RUN pip install --no-cache-dir --no-deps . \
 && useradd -m -u 1000 app && mkdir -p /app/data && chown -R app /app/data
USER app

EXPOSE 8501 8000
# Dashboard by default; for the API run: docker run ... uvicorn actiongraph.api:app --host 0.0.0.0
CMD ["sh", "-c", "streamlit run dashboard/app.py --server.address 0.0.0.0 --server.port ${PORT} --server.headless true"]
