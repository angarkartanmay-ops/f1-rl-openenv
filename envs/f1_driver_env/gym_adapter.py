"""Gymnasium adapter for in-process SB3 training.

The OpenEnv HTTP interface is the canonical contract for *deployment*; for the
RL training inner loop we use this adapter to avoid the per-step JSON roundtrip
overhead. Same physics, same env, just a thin observation/action codec.
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from sim.track import Track

from .models import FDriverAction
from .server.environment import F1DriverEnvironment, observation_dim


class F1DriverGym(gym.Env):
    """Gymnasium wrapper around F1DriverEnvironment."""

    metadata = {"render_modes": []}

    def __init__(self, track: Track | None = None, seed: int | None = None):
        super().__init__()
        self._env = F1DriverEnvironment(track=track)
        self._seed = seed

        # observation: flat float vector
        self.observation_space = spaces.Box(
            low=-2.0, high=2.0, shape=(observation_dim(),), dtype=np.float32,
        )
        # 2D action: [steer, longitudinal]
        # longitudinal > 0 -> throttle = longitudinal, brake = 0
        # longitudinal < 0 -> throttle = 0, brake = -longitudinal
        # This makes throttle/brake mutually exclusive by construction so the
        # policy can't get stuck in a "press both equally hard" stall.
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

    # ------------------------------------------------------------------

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        obs = self._env.reset()
        return self._encode_obs(obs), {}

    def step(self, action):
        steer = float(np.clip(action[0], -1.0, 1.0))
        long_ = float(np.clip(action[1], -1.0, 1.0))
        throttle = max(0.0, long_)
        brake = max(0.0, -long_)
        obs = self._env.step(FDriverAction(steer=steer, throttle=throttle, brake=brake))
        terminated = obs.done
        truncated = False
        return self._encode_obs(obs), float(obs.reward), terminated, truncated, dict(obs.info)

    def _encode_obs(self, obs) -> np.ndarray:
        v = np.array(
            list(obs.car_state) + list(obs.lookahead) + list(obs.flags),
            dtype=np.float32,
        )
        return v

    # accessors for the strategist wrapper to control the inner env
    @property
    def underlying(self) -> F1DriverEnvironment:
        return self._env

    def set_strategy(self, ers_mode: int, drs_active: bool, brake_bias: float, fuel_mix: int):
        e = self._env
        e.ers_mode = int(ers_mode)
        e.drs_active = bool(drs_active)
        e.brake_bias = float(brake_bias)
        e.fuel_mix = int(fuel_mix)
