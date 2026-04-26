"""Pluggable driver policies for use inside the strategist env.

A driver policy maps the FDriverObservation flat encoding to an action
(steer/throttle/brake). We provide:

    - PurePursuitDriver: scripted PD controller. Decent starting policy that
      stays on track and drives at a reasonable speed. Used as the default
      "frozen" driver before any RL training has happened, so the strategist
      env is functional out of the box.

    - SB3PolicyDriver: wraps a trained stable-baselines3 model.
"""

from __future__ import annotations

import math
from typing import Protocol

import numpy as np

from .models import FDriverAction
from .server.environment import LOOKAHEAD_N


class DriverPolicy(Protocol):
    def act(self, obs_vec: np.ndarray) -> FDriverAction: ...


class PurePursuitDriver:
    """Geometric pure-pursuit + speed-control PD using lookahead points.

    Steer aims at the Nth lookahead point. Throttle/brake set by the angle
    to that point (sharper turn = more brake).
    """

    def __init__(self, target_v_kmh: float = 200.0, ers_speed_boost: bool = True):
        self.target_v = target_v_kmh / 3.6
        # When ERS is deployed (mode > 0) we let the driver target a higher speed,
        # making the strategist's ERS choice actually affect lap time.
        self.ers_speed_boost = ers_speed_boost

    def act(self, obs_vec: np.ndarray) -> FDriverAction:
        # decode obs_vec layout: [car_state(6), lookahead(2*N), flags(5)]
        car_state = obs_vec[:6]
        lookahead = obs_vec[6:6 + 2 * LOOKAHEAD_N].reshape(LOOKAHEAD_N, 2)
        flags = obs_vec[6 + 2 * LOOKAHEAD_N:]
        scale = LOOKAHEAD_N * 25.0
        v_now = max(0.0, float(car_state[0]) * 100.0)  # m/s

        # ERS mode is encoded as one-hot at flags[1..4]
        ers_mode = int(np.argmax(flags[1:5])) if len(flags) >= 5 else 1
        in_drs_zone = bool(flags[0]) if len(flags) >= 1 else False

        # Adaptive lookahead: distance scales with current speed.
        target_dist = max(20.0, 1.2 * v_now)
        idx = int(np.clip(round(target_dist / 25.0), 1, LOOKAHEAD_N - 1))
        tgt_x = float(lookahead[idx, 0]) * scale
        tgt_y = float(lookahead[idx, 1]) * scale

        angle_to_target = math.atan2(tgt_y, max(tgt_x, 1.0))
        steer = float(np.clip(angle_to_target * 1.6, -1.0, 1.0))

        # Curvature estimate
        near = lookahead[1] * scale
        far = lookahead[min(LOOKAHEAD_N - 1, idx)] * scale
        ang1 = math.atan2(near[1], max(near[0], 1.0))
        ang2 = math.atan2(far[1] - near[1], max(far[0] - near[0], 1.0))
        curvature = abs(ang2 - ang1)

        # Boost target speed when ERS is on a hot mode (the strategist's choice
        # actually matters — higher ERS lets the driver chase a higher target).
        boost = 1.0
        if self.ers_speed_boost:
            boost = {0: 0.95, 1: 1.0, 2: 1.10, 3: 1.18}.get(ers_mode, 1.0)
            if in_drs_zone:
                boost *= 1.05
        speed_target = self.target_v * boost * max(0.40, 1.0 - 1.2 * curvature)

        if v_now < speed_target * 0.95:
            return FDriverAction(steer=steer, throttle=1.0, brake=0.0)
        if v_now > speed_target * 1.10:
            brake = float(np.clip((v_now / speed_target - 1.0) * 2.0, 0.1, 0.7))
            return FDriverAction(steer=steer, throttle=0.0, brake=brake)
        return FDriverAction(steer=steer, throttle=0.6, brake=0.0)


class SB3PolicyDriver:
    """Wraps an SB3 PPO model trained on F1DriverGym.

    The encoded action is [steer, throttle*2-1, brake*2-1] in [-1,1]^3 (matches
    F1DriverGym.step). We invert that mapping here.
    """

    def __init__(self, model):
        self.model = model

    def act(self, obs_vec: np.ndarray) -> FDriverAction:
        action, _ = self.model.predict(obs_vec, deterministic=True)
        steer = float(np.clip(action[0], -1.0, 1.0))
        long_ = float(np.clip(action[1], -1.0, 1.0))
        throttle = max(0.0, long_)
        brake = max(0.0, -long_)
        return FDriverAction(steer=steer, throttle=throttle, brake=brake)
