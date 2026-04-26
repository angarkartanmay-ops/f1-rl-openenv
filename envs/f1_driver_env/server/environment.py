"""Server-side F1 driver environment.

One step = one physics tick (50 ms). One episode = one full lap, capped at
MAX_TICKS to avoid endless rollouts when a policy gets stuck.

The strategist-controlled flags (ERS mode, DRS active, brake bias, fuel mix)
are exposed as instance attributes that the strategist env can poke directly
when this Environment is used as a low-level component. Standalone, they
default to fixed values.
"""

from __future__ import annotations

import math
import os
import uuid
from typing import Any

from core import Environment
from sim import (
    BicycleCar,
    CarState,
    Track,
    build_synthetic_monza,
    build_synthetic_silverstone,
    driver_reward,
    lap_completion_reward,
)
from sim.reward import crash_reward
from sim.track import load_track

from ..models import FDriverAction, FDriverObservation, FDriverState

LOOKAHEAD_N = 8
LOOKAHEAD_SPACING_M = 25.0
MAX_TICKS_PER_LAP = 4000          # 200 s cap (rich budget for early policies)
MAX_OFF_TRACK_TICKS = 60          # 3 s off-track terminates as a "crash"


def _track_from_env() -> Track:
    """Pick a track based on env vars or default to synthetic Silverstone."""
    track_path = os.environ.get("F1_TRACK_PATH")
    track_name = os.environ.get("F1_TRACK", "silverstone").lower()
    if track_path:
        return load_track(track_path)
    if track_name == "monza":
        return build_synthetic_monza()
    return build_synthetic_silverstone()


class F1DriverEnvironment(Environment):
    """Low-level F1 driving environment, OpenEnv compatible."""

    def __init__(self, track: Track | None = None) -> None:
        self.track = track or _track_from_env()
        self.car = BicycleCar()
        self._car_state: CarState | None = None
        self._step_count = 0
        self._lap_count = 0
        self._off_track_ticks = 0
        self._personal_best: float | None = None
        self._last_lap_time: float | None = None
        self._episode_id = ""
        self._prev_progress = 0.0
        # strategist-controllable knobs (defaults reasonable for standalone use)
        self.ers_mode = 1
        self.drs_active = False
        self.brake_bias = 0.55
        self.fuel_mix = 1

    @property
    def action_class(self) -> type[FDriverAction]:
        return FDriverAction

    # ------------------------------------------------------------------

    def reset(self) -> FDriverObservation:
        x0, y0, h0 = self.track.start_pose()
        cs = self.car.reset(x0, y0, h0)
        cs.ers_mode = self.ers_mode
        cs.drs_active = self.drs_active
        cs.brake_bias = self.brake_bias
        cs.fuel_mix = self.fuel_mix
        self._car_state = cs
        self._step_count = 0
        self._off_track_ticks = 0
        self._lap_count = 0
        self._episode_id = uuid.uuid4().hex[:12]
        self._prev_progress = 0.0
        return self._build_observation(reward=0.0, done=False, info={})

    def step(self, action: FDriverAction) -> FDriverObservation:
        if self._car_state is None:
            return self.reset()

        cs = self._car_state
        # apply strategist-controlled flags (could change between ticks)
        cs.ers_mode = self.ers_mode
        cs.drs_active = self.drs_active
        cs.brake_bias = self.brake_bias
        cs.fuel_mix = self.fuel_mix

        progress_before = self.track.progress(cs.x, cs.y)
        in_drs_zone = self.track.in_drs_zone(progress_before)
        on_track = self.track.on_track(cs.x, cs.y)

        cs = self.car.step(
            cs,
            steer=float(action.steer),
            throttle=float(action.throttle),
            brake=float(action.brake),
            on_track=on_track,
            in_drs_zone=in_drs_zone,
        )
        self._car_state = cs
        self._step_count += 1
        self._off_track_ticks = self._off_track_ticks + 1 if not on_track else 0

        progress_after = self.track.progress(cs.x, cs.y)
        # detect wrap (lap completion)
        delta = progress_after - progress_before
        L = self.track.total_length
        if delta < -L * 0.5:
            # wrapped past the start/finish line
            delta += L
            self._lap_count += 1
            self._last_lap_time = cs.lap_time
            if self._personal_best is None or cs.lap_time < self._personal_best:
                self._personal_best = cs.lap_time
            done = True
            reward = lap_completion_reward(cs.lap_time, self._personal_best_for_reward())
            return self._build_observation(
                reward=reward,
                done=done,
                info={
                    "event": "lap_complete",
                    "lap_time_s": cs.lap_time,
                    "personal_best_s": self._personal_best,
                },
            )

        lateral = self.track.lateral_offset(cs.x, cs.y)
        per_step = driver_reward(
            progress_delta_m=delta,
            lateral_offset_m=lateral,
            track_half_width_m=self.track.width * 0.5,
            on_track=on_track,
            speed_mps=cs.v,
        )

        # crash termination
        if self._off_track_ticks >= MAX_OFF_TRACK_TICKS:
            return self._build_observation(
                reward=crash_reward(),
                done=True,
                info={"event": "crashed", "off_track_ticks": self._off_track_ticks},
            )

        # timeout termination — make this strictly worse than crashing so
        # the agent prefers attempting a fast lap over standing still.
        if self._step_count >= MAX_TICKS_PER_LAP:
            return self._build_observation(
                reward=-100.0,
                done=True,
                info={"event": "timeout", "step_count": self._step_count},
            )

        return self._build_observation(reward=per_step, done=False, info={})

    @property
    def state(self) -> FDriverState:
        cs = self._car_state
        if cs is None:
            cs = CarState()
        return FDriverState(
            episode_id=self._episode_id,
            step_count=self._step_count,
            track_name=self.track.name,
            track_length_m=float(self.track.total_length),
            lap_count=self._lap_count,
            personal_best_s=self._personal_best,
            last_lap_time_s=self._last_lap_time,
            pose=(cs.x, cs.y, cs.yaw),
            speed_kmh=cs.v * 3.6,
            ers_energy_mj=cs.ers_energy,
        )

    # ------------------------------------------------------------------

    def _personal_best_for_reward(self) -> float | None:
        # we want lap_completion_reward to compare against the *previous* PB,
        # not the freshly-updated one
        if self._personal_best is None:
            return None
        # if the new lap time was the PB itself, return None so the bonus formula treats
        # it as "no prior PB to beat"
        if self._last_lap_time is not None and self._personal_best >= self._last_lap_time:
            return None
        return self._personal_best

    def _build_observation(self, reward: float, done: bool, info: dict[str, Any]) -> FDriverObservation:
        cs = self._car_state
        assert cs is not None
        # car-frame observation
        s = self.track.progress(cs.x, cs.y)
        lateral = self.track.lateral_offset(cs.x, cs.y)
        track_heading = self.track.heading_at(s)
        heading_err = math.atan2(math.sin(cs.yaw - track_heading), math.cos(cs.yaw - track_heading))

        car_obs = [
            cs.v / 100.0,                           # ~1 at 360 km/h
            lateral / (self.track.width * 0.5),     # ~±1 at edges
            heading_err / math.pi,
            cs.ers_energy / 4.0,
            cs.fuel_kg / 110.0,
            cs.brake_bias,
        ]
        la = self.track.lookahead(cs.x, cs.y, cs.yaw, n=LOOKAHEAD_N, spacing_m=LOOKAHEAD_SPACING_M)
        # normalize lookahead distances
        la_norm = (la / (LOOKAHEAD_N * LOOKAHEAD_SPACING_M)).flatten().tolist()

        ers_oh = [0.0] * 4
        ers_oh[max(0, min(3, cs.ers_mode))] = 1.0
        flags = [1.0 if self.track.in_drs_zone(s) else 0.0, *ers_oh]

        return FDriverObservation(
            done=done,
            reward=reward,
            info=info,
            car_state=car_obs,
            lookahead=la_norm,
            flags=flags,
            lap_progress=float(s / max(self.track.total_length, 1.0)),
        )


def observation_dim() -> int:
    """Total length of the flat observation vector consumed by gymnasium adapter."""
    return 6 + 2 * LOOKAHEAD_N + 5  # car_state + lookahead xy + flags
