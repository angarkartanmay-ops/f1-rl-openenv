"""End-to-end smoke test: every env reachable, every API works.

Run:
    python -m tools.smoke_test
"""

from __future__ import annotations

import sys

import numpy as np

from envs.f1_driver_env.gym_adapter import F1DriverGym
from envs.f1_strategist_env.gym_adapter import F1StrategistGym
from envs.f1_hierarchical_env.gym_adapter import F1HierarchicalGym
from envs.f1_driver_env.server.environment import F1DriverEnvironment, observation_dim
from envs.f1_strategist_env.server.environment import F1StrategistEnvironment
from envs.f1_hierarchical_env.server.environment import F1HierarchicalEnvironment
from envs.f1_driver_env.models import FDriverAction
from envs.f1_strategist_env.models import FStrategistAction
from envs.f1_hierarchical_env.models import FHierAction


def smoke_native(name: str, env, action_factory) -> None:
    print(f"\n=== {name} (native) ===")
    obs = env.reset()
    print(f"  reset: done={obs.done}")
    for i in range(5):
        obs = env.step(action_factory())
        if obs.done:
            print(f"  step {i}: terminated, info={obs.info}")
            break
    print(f"  state: {env.state}")


def smoke_gym(name: str, env_cls) -> None:
    print(f"\n=== {name} (gym) ===")
    env = env_cls()
    obs, _ = env.reset()
    print(f"  obs shape: {obs.shape}, action_space: {env.action_space.shape}")
    for i in range(5):
        a = env.action_space.sample()
        obs, r, term, trunc, info = env.step(a)
        if term or trunc:
            print(f"  step {i}: terminated, info={info}")
            break


def main() -> int:
    smoke_native("f1_driver_env", F1DriverEnvironment(),
                 lambda: FDriverAction(steer=0.0, throttle=1.0, brake=0.0))
    smoke_native("f1_strategist_env", F1StrategistEnvironment(),
                 lambda: FStrategistAction(ers_mode=2, drs_request=1, brake_bias=0.55, fuel_mix=1))
    smoke_native("f1_hierarchical_env", F1HierarchicalEnvironment(),
                 lambda: FHierAction(ers_mode=2, drs_request=1, brake_bias=0.55, fuel_mix=1))

    smoke_gym("f1_driver_env", F1DriverGym)
    smoke_gym("f1_strategist_env", F1StrategistGym)
    smoke_gym("f1_hierarchical_env", F1HierarchicalGym)

    print(f"\nALL OK. observation_dim(driver) = {observation_dim()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
