"""Typed contracts for the f1_driver_env (low-level driving)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from core import Action, Observation, State


@dataclass
class FDriverAction(Action):
    """Continuous driver controls.

    steer:    [-1, 1]  full left / full right
    throttle: [ 0, 1]
    brake:    [ 0, 1]
    """
    steer: float = 0.0
    throttle: float = 0.0
    brake: float = 0.0


@dataclass
class FDriverObservation(Observation):
    """What the agent sees each tick.

    car_state[0..5]   : speed_mps, lateral_offset_m, heading_err_rad, ers_norm, fuel_norm, brake_bias
    lookahead         : flattened (n_points, 2) array of upcoming centerline pts in car frame
    flags             : [drs_zone, ers_mode_one_hot(4)]
    Plus reward, done, info inherited from core.Observation.
    """
    car_state: list[float] = field(default_factory=list)
    lookahead: list[float] = field(default_factory=list)
    flags: list[float] = field(default_factory=list)
    lap_progress: float = 0.0


@dataclass
class FDriverState(State):
    """Inspection-only state for /state endpoint."""
    track_name: str = ""
    track_length_m: float = 0.0
    lap_count: int = 0
    personal_best_s: float | None = None
    last_lap_time_s: float | None = None
    pose: tuple[float, float, float] = (0.0, 0.0, 0.0)
    speed_kmh: float = 0.0
    ers_energy_mj: float = 0.0
