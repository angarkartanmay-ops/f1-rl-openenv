"""FastAPI entry point for f1_driver_env.

Run:
    uvicorn envs.f1_driver_env.server.app:app --port 8000
Or set track via env:
    F1_TRACK=monza uvicorn envs.f1_driver_env.server.app:app
"""

from core import create_fastapi_app

from .environment import F1DriverEnvironment

env = F1DriverEnvironment()
app = create_fastapi_app(env)
