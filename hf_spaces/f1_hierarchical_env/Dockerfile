FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Python deps (cached separately from source)
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Source — the build script copies these from the repo root
COPY core/ ./core/
COPY sim/ ./sim/
COPY envs/ ./envs/

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1
ENV F1_ENV=f1_hierarchical_env

EXPOSE 7860

CMD ["sh", "-c", "uvicorn envs.${F1_ENV}.server.app:app --host 0.0.0.0 --port 7860"]
