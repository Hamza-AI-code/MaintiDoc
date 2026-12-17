FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt-get/lists/*

COPY pyproject.toml ./
RUN pip install --upgrade pip && pip install .

COPY . .
CMD ["uvicorn", "maintidoc.api:app", "--host", "0.0.0.0", "--port", "8000"]

