"""FastAPI entry point for f1_hierarchical_env.

If F1_DRIVER_CHECKPOINT is set in the env, the inner driver is loaded from
that SB3 PPO checkpoint. Otherwise pure-pursuit is used.
"""

from core import create_fastapi_app

from .environment import F1HierarchicalEnvironment

env = F1HierarchicalEnvironment()
app = create_fastapi_app(env)
