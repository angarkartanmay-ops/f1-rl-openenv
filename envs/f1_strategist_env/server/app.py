"""FastAPI entry point for f1_strategist_env."""

from core import create_fastapi_app

from .environment import F1StrategistEnvironment

env = F1StrategistEnvironment()
app = create_fastapi_app(env)
