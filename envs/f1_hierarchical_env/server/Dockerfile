FROM python:3.11-slim

# Build context = repo root.
#   docker build -f envs/f1_hierarchical_env/server/Dockerfile -t f1-hier .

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

# Optional: include stable-baselines3 to load a trained PPO checkpoint via
# F1_DRIVER_CHECKPOINT. Build with --build-arg WITH_SB3=1.
ARG WITH_SB3=0
RUN if [ "$WITH_SB3" = "1" ]; then pip install --no-cache-dir "stable-baselines3>=2.3"; fi

COPY core/ ./core/
COPY sim/ ./sim/
COPY envs/__init__.py ./envs/
COPY envs/f1_driver_env/ ./envs/f1_driver_env/
COPY envs/f1_strategist_env/ ./envs/f1_strategist_env/
COPY envs/f1_hierarchical_env/ ./envs/f1_hierarchical_env/

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1
EXPOSE 7860

CMD ["uvicorn", "envs.f1_hierarchical_env.server.app:app", "--host", "0.0.0.0", "--port", "7860"]
