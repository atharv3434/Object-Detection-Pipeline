FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml .
COPY src/ src/
COPY configs/ configs/
RUN pip install --no-cache-dir --no-deps -e .

RUN mkdir -p data/raw checkpoints submissions

ENTRYPOINT ["detection-pipeline"]
CMD ["--help"]
