"""Server-side strategist environment.

Composition: the strategist *contains* a F1DriverEnvironment plus a frozen
driver policy. One strategist step = one track sector (~1/N of a lap, default
N=8). Inside one sector the driver runs at 20 Hz advancing physics; the
strategist's chosen flags (ERS / DRS / brake bias / fuel mix) hold constant
through that sector.

Episode ends on full lap completion or if the inner driver crashes.
"""

from __future__ import annotations

import math
import os
import uuid
from typing import Any, Optional

import numpy as np

from core import Environment
from envs.f1_driver_env.drivers import DriverPolicy, PurePursuitDriver
from envs.f1_driver_env.models import FDriverAction, FDriverObservation
from envs.f1_driver_env.server.environment import (
    F1DriverEnvironment,
    LOOKAHEAD_N,
    observation_dim,
)
from sim import Track

from ..models import FStrategistAction, FStrategistObservation, FStrategistState

DEFAULT_SECTORS_PER_LAP = 8
MAX_TICKS_PER_SECTOR = 800


def _flatten_driver_obs(obs: FDriverObservation) -> np.ndarray:
    return np.array(
        list(obs.car_state) + list(obs.lookahead) + list(obs.flags),
        dtype=np.float32,
    )


class F1StrategistEnvironment(Environment):
    def __init__(
        self,
        track: Track | None = None,
        driver: DriverPolicy | None = None,
        sectors_per_lap: int = DEFAULT_SECTORS_PER_LAP,
    ) -> None:
        self._inner = F1DriverEnvironment(track=track)
        self._driver: DriverPolicy = driver or PurePursuitDriver()
        self.sectors_per_lap = sectors_per_lap
        self._sector = 0
        self._episode_id = ""
        self._step_count = 0
        self._last_obs_payload: Optional[FDriverObservation] = None

    @property
    def action_class(self) -> type[FStrategistAction]:
        return FStrategistAction

    # ------------------------------------------------------------------

    def reset(self) -> FStrategistObservation:
        obs = self._inner.reset()
        self._last_obs_payload = obs
        self._sector = 0
        self._step_count = 0
        self._episode_id = uuid.uuid4().hex[:12]
        return self._build_observation(reward=0.0, done=False, info={})

    def step(self, action: FStrategistAction) -> FStrategistObservation:
        # apply strategy
        ers_mode = int(np.clip(action.ers_mode, 0, 3))
        drs_request = bool(action.drs_request)
        bias = float(np.clip(action.brake_bias, 0.40, 0.70))
        fuel_mix = int(np.clip(action.fuel_mix, 0, 2))

        self._inner.ers_mode = ers_mode
        self._inner.drs_active = drs_request  # only effective in DRS zones (track-gated)
        self._inner.brake_bias = bias
        self._inner.fuel_mix = fuel_mix

        sector_target_progress = ((self._sector + 1) / self.sectors_per_lap)
        sector_reward = 0.0
        ticks = 0
        sector_done = False
        info: dict[str, Any] = {}

        while ticks < MAX_TICKS_PER_SECTOR:
            obs_vec = _flatten_driver_obs(self._last_obs_payload)
            d_action = self._driver.act(obs_vec)
            obs = self._inner.step(d_action)
            self._last_obs_payload = obs
            sector_reward += float(obs.reward)
            ticks += 1
            if obs.done:
                # propagate terminal
                self._step_count += 1
                info = dict(obs.info)
                return self._build_observation(
                    reward=sector_reward, done=True, info=info,
                )
            if obs.lap_progress >= sector_target_progress:
                sector_done = True
                break

        self._sector += 1
        self._step_count += 1

        # strategist gets a small shaping reward each sector based on the inner driver's running reward
        # plus a tiny bonus for ERS budget remaining at this lap progress (encourages saving for fast sectors)
        shaping = 0.0
        if self._last_obs_payload is not None:
            ers_norm = self._last_obs_payload.car_state[3]
            shaping = 0.5 * ers_norm

        if not sector_done:
            info["event"] = "sector_timeout"

        return self._build_observation(
            reward=sector_reward + shaping,
            done=False,
            info=info,
        )

    @property
    def state(self) -> FStrategistState:
        inner_state = self._inner.state
        kind = type(self._driver).__name__
        return FStrategistState(
            episode_id=self._episode_id,
            step_count=self._step_count,
            track_name=inner_state.track_name,
            lap_count=inner_state.lap_count,
            personal_best_s=inner_state.personal_best_s,
            driver_kind=kind,
            sectors_per_lap=self.sectors_per_lap,
        )

    # ------------------------------------------------------------------

    def _build_observation(self, reward: float, done: bool, info: dict[str, Any]) -> FStrategistObservation:
        inner = self._last_obs_payload
        assert inner is not None
        # estimate pb_delta: how does our current lap_time compare to PB pace at this progress?
        cs = self._inner._car_state  # internal access
        pb = self._inner._personal_best
        pb_delta_pred = 0.0
        if pb is not None and inner.lap_progress > 0.05:
            # at progress p, PB-pace lap_time would be p * pb. If actual > p*pb, we're behind.
            expected_so_far = pb * inner.lap_progress
            pb_delta_pred = float(cs.lap_time - expected_so_far)
        in_drs = bool(inner.flags[0]) if inner.flags else False

        return FStrategistObservation(
            done=done,
            reward=reward,
            info=info,
            sector=self._sector,
            n_sectors=self.sectors_per_lap,
            lap_progress=float(inner.lap_progress),
            speed_kmh=float(cs.v * 3.6),
            ers_energy_mj=float(cs.ers_energy),
            fuel_kg=float(cs.fuel_kg),
            personal_best_s=pb,
            pb_delta_pred_s=pb_delta_pred,
            in_drs_zone=in_drs,
        )


# ---------- gym adapter -----------------------------------------------------

def strategist_observation_dim() -> int:
    """Size of flat obs: [sector/n, lap_progress, speed_norm, ers_norm, fuel_norm,
    pb_delta_norm, in_drs, sector_one_hot(N)]."""
    return 7 + DEFAULT_SECTORS_PER_LAP


def encode_strategist_obs(o: FStrategistObservation) -> np.ndarray:
    base = [
        (o.sector / max(o.n_sectors, 1)),
        o.lap_progress,
        o.speed_kmh / 360.0,
        o.ers_energy_mj / 4.0,
        o.fuel_kg / 110.0,
        np.clip(o.pb_delta_pred_s / 5.0, -2.0, 2.0),
        1.0 if o.in_drs_zone else 0.0,
    ]
    one_hot = [0.0] * o.n_sectors
    if 0 <= o.sector < o.n_sectors:
        one_hot[o.sector] = 1.0
    return np.array(base + one_hot, dtype=np.float32)
