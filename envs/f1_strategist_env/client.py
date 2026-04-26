"""HTTP client for a remotely-served F1StrategistEnvironment."""

from __future__ import annotations

from typing import Any

from core import HTTPEnvClient

from .models import FStrategistAction, FStrategistObservation, FStrategistState


class F1StrategistEnv(HTTPEnvClient[FStrategistAction, FStrategistObservation]):
    def _step_payload(self, action: FStrategistAction) -> dict[str, Any]:
        return {
            "ers_mode": int(action.ers_mode),
            "drs_request": int(action.drs_request),
            "brake_bias": float(action.brake_bias),
            "fuel_mix": int(action.fuel_mix),
        }

    def _parse_observation(self, payload: dict[str, Any]) -> FStrategistObservation:
        return FStrategistObservation(
            done=bool(payload.get("done", False)),
            reward=float(payload.get("reward", 0.0)),
            info=payload.get("info", {}) or {},
            sector=int(payload.get("sector", 0)),
            n_sectors=int(payload.get("n_sectors", 0)),
            lap_progress=float(payload.get("lap_progress", 0.0)),
            speed_kmh=float(payload.get("speed_kmh", 0.0)),
            ers_energy_mj=float(payload.get("ers_energy_mj", 0.0)),
            fuel_kg=float(payload.get("fuel_kg", 0.0)),
            personal_best_s=payload.get("personal_best_s"),
            pb_delta_pred_s=float(payload.get("pb_delta_pred_s", 0.0)),
            in_drs_zone=bool(payload.get("in_drs_zone", False)),
        )

    def _parse_state(self, payload: dict[str, Any]) -> FStrategistState:
        return FStrategistState(
            episode_id=payload.get("episode_id", ""),
            step_count=int(payload.get("step_count", 0)),
            track_name=payload.get("track_name", ""),
            lap_count=int(payload.get("lap_count", 0)),
            personal_best_s=payload.get("personal_best_s"),
            driver_kind=payload.get("driver_kind", "pure-pursuit"),
            sectors_per_lap=int(payload.get("sectors_per_lap", 8)),
        )
