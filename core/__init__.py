"""OpenEnv-compatible base classes vendored locally.

API mirrors meta-pytorch/OpenEnv: Action, Observation, State, StepResult,
Environment, create_fastapi_app, HTTPEnvClient. If/when the upstream
package is installed, downstream code can drop these in favor of it.
"""

from .types import Action, Observation, State, StepResult
from .env_server import Environment, create_fastapi_app
from .http_env_client import HTTPEnvClient

__all__ = [
    "Action",
    "Observation",
    "State",
    "StepResult",
    "Environment",
    "create_fastapi_app",
    "HTTPEnvClient",
]
