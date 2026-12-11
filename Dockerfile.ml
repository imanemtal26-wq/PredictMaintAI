
FROM python:3.13-slim

LABEL maintainer="Safae Assal"
LABEL project="PredictMaintAI - PFA B11"

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV MPLBACKEND=Agg
ENV PIP_NO_CACHE_DIR=1

COPY requirements-ml.txt .

RUN python -m pip install --no-cache-dir -r requirements-ml.txt

COPY src/ ./src/
COPY tests/ ./tests/
COPY dashboard/ ./dashboard/

RUN mkdir -p data/raw \
    data/processed \
    models \
    docs/figures

EXPOSE 8501

CMD ["python", "-m", "streamlit", "run", "dashboard/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
