"""Programmatic grader for the F1 Strategist environment."""

from __future__ import annotations

from typing import Any, Callable

from .models import FStrategistAction


PolicyFn = Callable[[Any], dict[str, Any]]


def _baseline_policy(obs: Any) -> dict[str, Any]:
    return {"ers_mode": 1, "drs_request": 1, "brake_bias": 0.55, "fuel_mix": 1}


def grade(env, policy: PolicyFn, n_laps: int = 3) -> dict[str, Any]:
    times: list[float | None] = []
    completed = 0

    for _ in range(n_laps):
        obs = env.reset()
        done = False
        info: dict[str, Any] = {}
        while not done:
            try:
                d = policy(obs)
            except Exception:
                d = _baseline_policy(obs)
            obs = env.step(FStrategistAction(
                ers_mode=int(d.get("ers_mode", 1)),
                drs_request=int(d.get("drs_request", 0)),
                brake_bias=float(d.get("brake_bias", 0.55)),
                fuel_mix=int(d.get("fuel_mix", 1)),
            ))
            done = obs.done
            info = obs.info if isinstance(obs.info, dict) else {}

        if info.get("event") == "lap_complete":
            times.append(float(info["lap_time_s"]))
            completed += 1
        else:
            times.append(None)

    valid = [t for t in times if t is not None]
    best = min(valid) if valid else None
    return {
        "n_laps": n_laps,
        "completed": completed,
        "lap_times_s": times,
        "best_lap_s": best,
        "completion_rate": completed / max(n_laps, 1),
        "speed_score": round(max(0.0, min(1.0, (50.0 - best) / 15.0)), 4) if best else 0.0,
    }
