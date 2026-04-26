FROM python:3.11-slim

# Build context = repo root.
#   docker build -f envs/f1_strategist_env/server/Dockerfile -t f1-strategist .

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    "fastapi>=0.110" \
    "uvicorn[standard]>=0.27" \
    "pydantic>=2.6" \
    "numpy>=1.26" \
    "scipy>=1.11" \
    "httpx>=0.27"

COPY core/ ./core/
COPY sim/ ./sim/
COPY envs/__init__.py ./envs/
COPY envs/f1_driver_env/ ./envs/f1_driver_env/
COPY envs/f1_strategist_env/ ./envs/f1_strategist_env/

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1
EXPOSE 7860

CMD ["uvicorn", "envs.f1_strategist_env.server.app:app", "--host", "0.0.0.0", "--port", "7860"]
