"""Programmatic grader for the F1 Hierarchical environment.

Runs a small evaluation suite against a callable policy and returns a
score dict. The hackathon's Round-1 evaluation calls this kind of
function; downstream LLM scoring also benefits from structured output.

Usage in code:

    from envs.f1_hierarchical_env.server.environment import F1HierarchicalEnvironment
    from envs.f1_hierarchical_env.grader import grade

    env = F1HierarchicalEnvironment()
    def my_policy(obs):
        return {"ers_mode": 2, "drs_request": 1, "brake_bias": 0.55, "fuel_mix": 1}
    print(grade(env, my_policy, n_laps=3))
"""

from __future__ import annotations

from typing import Any, Callable

from .models import FHierAction


PolicyFn = Callable[[Any], dict[str, Any]]


def _baseline_policy(obs: Any) -> dict[str, Any]:
    """Always-medium-ERS, DRS-on baseline. Lap time ~42.8 s on synth Silverstone."""
    return {"ers_mode": 1, "drs_request": 1, "brake_bias": 0.55, "fuel_mix": 1}


def grade(env, policy: PolicyFn, n_laps: int = 3) -> dict[str, Any]:
    """Run `n_laps` laps with `policy`. Returns scores + per-lap diagnostics.

    Score components (each in [0, 1]):
        - completion_rate: fraction of laps that completed (no crash / timeout)
        - speed_score:    1.0 at 35 s lap, 0.0 at >= 50 s lap, linear in between
        - improvement:    +1 per second beaten vs baseline (clamped to [0, 1])
        - overall:        weighted mean of the above
    """
    times: list[float | None] = []
    crashes = 0
    completed = 0

    for _ in range(n_laps):
        obs = env.reset()
        done = False
        info: dict[str, Any] = {}
        while not done:
            try:
                action_dict = policy(obs)
            except Exception as exc:
                action_dict = _baseline_policy(obs)
                info["policy_exception"] = str(exc)
            obs = env.step(FHierAction(
                ers_mode=int(action_dict.get("ers_mode", 1)),
                drs_request=int(action_dict.get("drs_request", 0)),
                brake_bias=float(action_dict.get("brake_bias", 0.55)),
                fuel_mix=int(action_dict.get("fuel_mix", 1)),
            ))
            done = obs.done
            info = obs.info if isinstance(obs.info, dict) else {}

        if info.get("event") == "lap_complete":
            times.append(float(info["lap_time_s"]))
            completed += 1
        else:
            times.append(None)
            if info.get("event") == "crashed":
                crashes += 1

    completion_rate = completed / max(n_laps, 1)
    valid_times = [t for t in times if t is not None]
    best = min(valid_times) if valid_times else None
    mean = sum(valid_times) / len(valid_times) if valid_times else None

    if best is None:
        speed_score = 0.0
        improvement = 0.0
    else:
        speed_score = max(0.0, min(1.0, (50.0 - best) / 15.0))  # 0 at 50s, 1 at 35s
        baseline = 42.80  # naive always-medium-ERS lap time
        improvement = max(0.0, min(1.0, baseline - best))

    overall = 0.5 * completion_rate + 0.3 * speed_score + 0.2 * improvement

    return {
        "n_laps": n_laps,
        "completed": completed,
        "crashes": crashes,
        "lap_times_s": times,
        "best_lap_s": best,
        "mean_lap_s": mean,
        "completion_rate": completion_rate,
        "speed_score": round(speed_score, 4),
        "improvement_vs_baseline": round(improvement, 4),
        "overall_score": round(overall, 4),
    }


def baseline_score(env, n_laps: int = 3) -> dict[str, Any]:
    """Convenience: grade the always-medium-ERS baseline policy."""
    return grade(env, _baseline_policy, n_laps=n_laps)
