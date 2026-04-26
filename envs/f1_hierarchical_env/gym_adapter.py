"""Gymnasium adapter for the hierarchical env (mirrors strategist adapter)."""

from __future__ import annotations

import os
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from envs.f1_driver_env.drivers import DriverPolicy
from envs.f1_strategist_env.server.environment import (
    encode_strategist_obs,
    strategist_observation_dim,
    DEFAULT_SECTORS_PER_LAP,
)

from .models import FHierAction
from .server.environment import F1HierarchicalEnvironment, _load_driver_from_env


class F1HierarchicalGym(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, driver: DriverPolicy | None = None, sectors_per_lap: int = DEFAULT_SECTORS_PER_LAP):
        super().__init__()
        if driver is None:
            driver = _load_driver_from_env()  # may still be None -> pure-pursuit fallback
        self._env = F1HierarchicalEnvironment(sectors_per_lap=sectors_per_lap, driver=driver)
        self.observation_space = spaces.Box(
            low=-2.0, high=2.0, shape=(strategist_observation_dim(),), dtype=np.float32,
        )
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        obs = self._env.reset()
        return encode_strategist_obs(obs), {}

    def step(self, action):
        ers = int(np.clip((action[0] + 1.0) * 2.0, 0, 3.999))
        drs = 1 if action[1] > 0.0 else 0
        bias = float(np.clip(0.55 + 0.15 * action[2], 0.40, 0.70))
        fuel = int(np.clip((action[3] + 1.0) * 1.5, 0, 2.999))
        a = FHierAction(ers_mode=ers, drs_request=drs, brake_bias=bias, fuel_mix=fuel)
        obs = self._env.step(a)
        return encode_strategist_obs(obs), float(obs.reward), obs.done, False, dict(obs.info)
