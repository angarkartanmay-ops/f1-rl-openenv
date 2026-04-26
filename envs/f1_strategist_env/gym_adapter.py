"""Gymnasium adapter for in-process strategist training."""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from envs.f1_driver_env.drivers import DriverPolicy

from .models import FStrategistAction
from .server.environment import (
    F1StrategistEnvironment,
    encode_strategist_obs,
    strategist_observation_dim,
    DEFAULT_SECTORS_PER_LAP,
)


class F1StrategistGym(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, driver: DriverPolicy | None = None, sectors_per_lap: int = DEFAULT_SECTORS_PER_LAP):
        super().__init__()
        self._env = F1StrategistEnvironment(driver=driver, sectors_per_lap=sectors_per_lap)
        self.observation_space = spaces.Box(
            low=-2.0, high=2.0, shape=(strategist_observation_dim(),), dtype=np.float32,
        )
        # Action [-1,1]^4: discretized internally
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        obs = self._env.reset()
        return encode_strategist_obs(obs), {}

    def step(self, action):
        ers = int(np.clip((action[0] + 1.0) * 2.0, 0, 3.999))      # -> 0..3
        drs = 1 if action[1] > 0.0 else 0
        bias = float(np.clip(0.55 + 0.15 * action[2], 0.40, 0.70))  # -> 0.40..0.70
        fuel = int(np.clip((action[3] + 1.0) * 1.5, 0, 2.999))     # -> 0..2
        a = FStrategistAction(
            ers_mode=ers, drs_request=drs, brake_bias=bias, fuel_mix=fuel,
        )
        obs = self._env.step(a)
        terminated = obs.done
        truncated = False
        return encode_strategist_obs(obs), float(obs.reward), terminated, truncated, dict(obs.info)
