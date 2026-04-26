"""Programmatic grader for the F1 Driver environment."""

from __future__ import annotations

from typing import Any, Callable

from .models import FDriverAction


PolicyFn = Callable[[Any], dict[str, float]]


def grade(env, policy: PolicyFn, n_laps: int = 3) -> dict[str, Any]:
    times: list[float | None] = []
    crashes = 0
    completed = 0

    for _ in range(n_laps):
        obs = env.reset()
        done = False
        info: dict[str, Any] = {}
        ticks = 0
        while not done:
            try:
                a = policy(obs)
            except Exception:
                a = {"steer": 0.0, "throttle": 1.0, "brake": 0.0}
            obs = env.step(FDriverAction(
                steer=float(a.get("steer", 0.0)),
                throttle=float(a.get("throttle", 0.0)),
                brake=float(a.get("brake", 0.0)),
            ))
            done = obs.done
            info = obs.info if isinstance(obs.info, dict) else {}
            ticks += 1

        if info.get("event") == "lap_complete":
            times.append(float(info["lap_time_s"]))
            completed += 1
        elif info.get("event") == "crashed":
            crashes += 1
            times.append(None)
        else:
            times.append(None)

    valid = [t for t in times if t is not None]
    return {
        "n_laps": n_laps,
        "completed": completed,
        "crashes": crashes,
        "lap_times_s": times,
        "best_lap_s": min(valid) if valid else None,
        "completion_rate": completed / max(n_laps, 1),
    }
