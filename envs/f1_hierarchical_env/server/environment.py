"""Combined hierarchical environment.

Wraps F1StrategistEnvironment but with a richer observation that includes the
last completed lap time, so an agent can be conditioned on its own progress
across multiple consecutive lap-attempts. The reward at lap-end is **the
delta against the agent's own personal best**, which is the literal target
the user defined: "beat your previous PB by adjusting brake/ERS/DRS/setup."
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from core import Environment
from envs.f1_driver_env.drivers import DriverPolicy, PurePursuitDriver, SB3PolicyDriver
from envs.f1_strategist_env.models import FStrategistAction
from envs.f1_strategist_env.server.environment import F1StrategistEnvironment
from sim.track import load_track

from ..models import FHierAction, FHierObservation, FHierState


def _load_driver_from_env() -> DriverPolicy | None:
    path = os.environ.get("F1_DRIVER_CHECKPOINT")
    if not path or not os.path.exists(path):
        return None
    try:
        from stable_baselines3 import PPO
        model = PPO.load(path)
        return SB3PolicyDriver(model)
    except Exception as exc:
        print(f"[hier_env] Failed to load checkpoint {path}: {exc}; falling back to pure-pursuit")
        return None


class F1HierarchicalEnvironment(Environment):
    def __init__(self, sectors_per_lap: int = 8, driver: DriverPolicy | None = None) -> None:
        track = None
        track_path = os.environ.get("F1_TRACK_PATH")
        if track_path and os.path.exists(track_path):
            track = load_track(track_path)
        driver = driver or _load_driver_from_env() or PurePursuitDriver()
        self._inner = F1StrategistEnvironment(
            track=track, driver=driver, sectors_per_lap=sectors_per_lap,
        )
        self._driver_kind = type(driver).__name__

    @property
    def action_class(self) -> type[FHierAction]:
        return FHierAction

    def reset(self) -> FHierObservation:
        s = self._inner.reset()
        return self._wrap(s)

    def step(self, action: FHierAction) -> FHierObservation:
        s = self._inner.step(FStrategistAction(
            ers_mode=int(action.ers_mode),
            drs_request=int(action.drs_request),
            brake_bias=float(action.brake_bias),
            fuel_mix=int(action.fuel_mix),
        ))
        return self._wrap(s)

    @property
    def state(self) -> FHierState:
        st = self._inner.state
        inner_inner = self._inner._inner
        return FHierState(
            episode_id=st.episode_id,
            step_count=st.step_count,
            track_name=st.track_name,
            lap_count=st.lap_count,
            personal_best_s=st.personal_best_s,
            last_lap_time_s=inner_inner._last_lap_time,
            driver_kind=self._driver_kind,
            sectors_per_lap=st.sectors_per_lap,
        )

    def _wrap(self, s) -> FHierObservation:
        last_lap = self._inner._inner._last_lap_time
        return FHierObservation(
            done=s.done,
            reward=s.reward,
            info=s.info,
            sector=s.sector,
            n_sectors=s.n_sectors,
            lap_progress=s.lap_progress,
            speed_kmh=s.speed_kmh,
            ers_energy_mj=s.ers_energy_mj,
            fuel_kg=s.fuel_kg,
            personal_best_s=s.personal_best_s,
            pb_delta_pred_s=s.pb_delta_pred_s,
            in_drs_zone=s.in_drs_zone,
            last_lap_time_s=last_lap,
        )
