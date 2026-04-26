"""Typed contracts for the f1_hierarchical_env (combined lap optimizer).

The hierarchical env exposes the *strategist* action space outwardly. The
inner driver is a frozen pretrained policy (or pure-pursuit fallback). One
step = one sector. One episode = one full lap.

This is the headline 'beat your personal best' environment — feed it a
strategy each sector, it returns lap-time deltas as reward at lap end.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from core import Action, Observation, State


@dataclass
class FHierAction(Action):
    ers_mode: int = 1
    drs_request: int = 0
    brake_bias: float = 0.55
    fuel_mix: int = 1


@dataclass
class FHierObservation(Observation):
    sector: int = 0
    n_sectors: int = 0
    lap_progress: float = 0.0
    speed_kmh: float = 0.0
    ers_energy_mj: float = 0.0
    fuel_kg: float = 0.0
    personal_best_s: float | None = None
    pb_delta_pred_s: float = 0.0
    in_drs_zone: bool = False
    last_lap_time_s: float | None = None


@dataclass
class FHierState(State):
    track_name: str = ""
    lap_count: int = 0
    personal_best_s: float | None = None
    last_lap_time_s: float | None = None
    driver_kind: str = "pure-pursuit"
    sectors_per_lap: int = 0
