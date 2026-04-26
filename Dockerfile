# Top-level Dockerfile.
#
# Used by Hugging Face Spaces (Docker SDK) — listens on $PORT (HF default 7860).
# Serves the f1_hierarchical_env (the full stack: strategist + driver + sim).
#
# Override the env that's served via the F1_ENV build/run arg if you want a
# different one:
#     docker build --build-arg F1_ENV=f1_strategist_env -t f1 .
#
# Local dev:
#     docker build -t f1-rl .
#     docker run --rm -p 7860:7860 f1-rl
#     curl -X POST localhost:7860/reset

FROM python:3.11-slim

WORKDIR /app

# Build deps for scipy / numpy wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# ---- Python deps first (cached layer) ----
COPY pyproject.toml ./
RUN pip install --no-cache-dir \
    "fastapi>=0.110" \
    "uvicorn[standard]>=0.27" \
    "pydantic>=2.6" \
    "numpy>=1.26" \
    "scipy>=1.11" \
    "httpx>=0.27"

# Optional: include stable-baselines3 so a trained PPO checkpoint can be loaded
# at runtime via F1_DRIVER_CHECKPOINT. Set --build-arg WITH_SB3=1 to bake it in.
ARG WITH_SB3=0
RUN if [ "$WITH_SB3" = "1" ]; then pip install --no-cache-dir "stable-baselines3>=2.3"; fi

# ---- App source ----
COPY core/ ./core/
COPY sim/ ./sim/
COPY envs/ ./envs/

# ---- Runtime config ----
# F1_ENV: which env's server.app to serve. Defaults to hierarchical.
# PORT:   which port to bind. HF Spaces sets this to 7860 automatically.
ENV F1_ENV=f1_hierarchical_env
ENV PORT=7860
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

EXPOSE 7860

# Use shell form so $PORT and $F1_ENV expand at container start time.
CMD uvicorn "envs.${F1_ENV}.server.app:app" --host 0.0.0.0 --port ${PORT}
