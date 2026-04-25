FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl ffmpeg libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
RUN pip install --upgrade pip && pip install .

COPY api_gateway ./api_gateway
COPY audio ./audio
COPY image ./image
COPY main.py ./

RUN mkdir -p /storage/sources /storage/outputs

ENV STORAGE_ROOT=/storage

EXPOSE 8080

CMD ["uvicorn", "api_gateway.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8080"]
