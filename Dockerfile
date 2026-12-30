FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt setup.py pyproject.toml ./
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY config/ ./config/
COPY src/ ./src/
COPY templates/ ./templates/
COPY static/ ./static/
COPY artifacts/models/FD001/production/ ./artifacts/models/FD001/production/
COPY app.py ./

RUN pip install --no-deps -e .

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]
