"""HTTP client for a remotely-served F1DriverEnvironment."""

from __future__ import annotations

from typing import Any

from core import HTTPEnvClient

from .models import FDriverAction, FDriverObservation, FDriverState


class F1DriverEnv(HTTPEnvClient[FDriverAction, FDriverObservation]):
    """Connect to a running f1_driver_env server.

    Usage:
        env = F1DriverEnv("http://localhost:8000")
        result = env.reset()
        for _ in range(1000):
            result = env.step(FDriverAction(steer=0.0, throttle=1.0, brake=0.0))
            if result.done: break
    """

    def _step_payload(self, action: FDriverAction) -> dict[str, Any]:
        return {"steer": action.steer, "throttle": action.throttle, "brake": action.brake}

    def _parse_observation(self, payload: dict[str, Any]) -> FDriverObservation:
        return FDriverObservation(
            done=bool(payload.get("done", False)),
            reward=float(payload.get("reward", 0.0)),
            info=payload.get("info", {}) or {},
            car_state=list(payload.get("car_state", [])),
            lookahead=list(payload.get("lookahead", [])),
            flags=list(payload.get("flags", [])),
            lap_progress=float(payload.get("lap_progress", 0.0)),
        )

    def _parse_state(self, payload: dict[str, Any]) -> FDriverState:
        return FDriverState(
            episode_id=payload.get("episode_id", ""),
            step_count=int(payload.get("step_count", 0)),
            track_name=payload.get("track_name", ""),
            track_length_m=float(payload.get("track_length_m", 0.0)),
            lap_count=int(payload.get("lap_count", 0)),
            personal_best_s=payload.get("personal_best_s"),
            last_lap_time_s=payload.get("last_lap_time_s"),
            pose=tuple(payload.get("pose", (0.0, 0.0, 0.0))),
            speed_kmh=float(payload.get("speed_kmh", 0.0)),
            ers_energy_mj=float(payload.get("ers_energy_mj", 0.0)),
        )
