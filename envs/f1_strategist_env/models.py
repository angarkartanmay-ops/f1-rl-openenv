"""Typed contracts for the f1_strategist_env (race-engineer / strategy)."""

from __future__ import annotations

from dataclasses import dataclass, field

from core import Action, Observation, State


@dataclass
class FStrategistAction(Action):
    """High-level strategy decisions.

    ers_mode:    0=off, 1=medium, 2=hotlap, 3=overtake (discrete)
    drs_request: 0/1 — auto-overridden by the env if not in a DRS zone
    brake_bias:  0.40..0.70 (continuous, clamped)
    fuel_mix:    0=lean, 1=standard, 2=rich (discrete)
    """
    ers_mode: int = 1
    drs_request: int = 0
    brake_bias: float = 0.55
    fuel_mix: int = 1


@dataclass
class FStrategistObservation(Observation):
    """Per-sector state for the strategist."""
    sector: int = 0
    n_sectors: int = 0
    lap_progress: float = 0.0
    speed_kmh: float = 0.0
    ers_energy_mj: float = 0.0
    fuel_kg: float = 0.0
    personal_best_s: float | None = None
    pb_delta_pred_s: float = 0.0  # predicted lap time minus PB at this point in lap
    in_drs_zone: bool = False


@dataclass
class FStrategistState(State):
    track_name: str = ""
    lap_count: int = 0
    personal_best_s: float | None = None
    driver_kind: str = "pure-pursuit"
    sectors_per_lap: int = 0
