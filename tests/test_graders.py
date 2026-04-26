"""Grader tests — these mirror what the hackathon's automated scorer
will run, so they double as a 'will my submission be accepted' check.
"""

from __future__ import annotations

from envs.f1_driver_env.grader import grade as grade_driver
from envs.f1_driver_env.server.environment import F1DriverEnvironment
from envs.f1_strategist_env.grader import grade as grade_strategist
from envs.f1_strategist_env.server.environment import F1StrategistEnvironment
from envs.f1_hierarchical_env.grader import grade as grade_hier, baseline_score
from envs.f1_hierarchical_env.server.environment import F1HierarchicalEnvironment


def test_driver_grader_runs():
    env = F1DriverEnvironment()
    out = grade_driver(env, lambda obs: {"steer": 0.0, "throttle": 1.0, "brake": 0.0}, n_laps=1)
    assert "best_lap_s" in out
    assert "completion_rate" in out
    assert 0.0 <= out["completion_rate"] <= 1.0


def test_strategist_grader_completes_lap():
    env = F1StrategistEnvironment()
    out = grade_strategist(env, lambda o: {"ers_mode": 1, "drs_request": 1, "brake_bias": 0.55, "fuel_mix": 1}, n_laps=1)
    assert out["completed"] == 1
    assert out["best_lap_s"] is not None and out["best_lap_s"] < 50.0


def test_hierarchical_grader_baseline():
    env = F1HierarchicalEnvironment()
    out = baseline_score(env, n_laps=1)
    assert out["completed"] == 1
    assert out["best_lap_s"] < 50.0
    assert out["overall_score"] > 0.0


def test_grader_handles_policy_exception():
    """If a buggy policy raises, the grader must not crash."""
    env = F1HierarchicalEnvironment()

    def bad_policy(_obs):
        raise RuntimeError("oops")

    out = grade_hier(env, bad_policy, n_laps=1)
    # bad_policy is fallback'd to baseline, so it should still complete
    assert out["completed"] == 1
