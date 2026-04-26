FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
COPY core/ ./core/
COPY sim/ ./sim/
COPY envs/__init__.py ./envs/
COPY envs/f1_driver_env/ ./envs/f1_driver_env/
COPY envs/f1_strategist_env/ ./envs/f1_strategist_env/
COPY envs/f1_hierarchical_env/ ./envs/f1_hierarchical_env/

# We need stable-baselines3 installed only if a checkpoint is supplied at runtime.
# Keep image lean by default; users can rebuild with --build-arg WITH_SB3=1 to include.
RUN pip install --no-cache-dir \
    "fastapi>=0.110" \
    "uvicorn[standard]>=0.27" \
    "pydantic>=2.6" \
    "numpy>=1.26" \
    "scipy>=1.11" \
    "httpx>=0.27"

ARG WITH_SB3=0
RUN if [ "$WITH_SB3" = "1" ]; then pip install --no-cache-dir "stable-baselines3>=2.3"; fi

ENV PYTHONPATH=/app
EXPOSE 8000

CMD ["uvicorn", "envs.f1_hierarchical_env.server.app:app", "--host", "0.0.0.0", "--port", "8000"]
