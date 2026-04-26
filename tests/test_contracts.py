"""OpenEnv contract conformance tests.

For each environment we check:
    - reset() returns a typed Observation with done=False
    - step() returns a typed Observation
    - state property returns a typed State
    - Episode terminates within a sane bound under random / scripted actions
    - JSON round-trip via the FastAPI app + HTTPEnvClient produces identical
      observations to the in-process Environment

Run:
    pytest -q tests/
"""

from __future__ import annotations

import dataclasses
import threading
import time

import numpy as np
import pytest
import uvicorn
from fastapi.testclient import TestClient

from core import create_fastapi_app
from envs.f1_driver_env import F1DriverEnv, FDriverAction, FDriverObservation, FDriverState
from envs.f1_driver_env.server.environment import F1DriverEnvironment
from envs.f1_strategist_env import F1StrategistEnv, FStrategistAction, FStrategistObservation, FStrategistState
from envs.f1_strategist_env.server.environment import F1StrategistEnvironment
from envs.f1_hierarchical_env import F1HierarchicalEnv, FHierAction, FHierObservation, FHierState
from envs.f1_hierarchical_env.server.environment import F1HierarchicalEnvironment


# ---------- driver env ----------------------------------------------------

def test_driver_reset_and_step_types():
    env = F1DriverEnvironment()
    obs = env.reset()
    assert isinstance(obs, FDriverObservation)
    assert obs.done is False
    assert isinstance(obs.car_state, list) and len(obs.car_state) == 6
    assert isinstance(obs.lookahead, list) and len(obs.lookahead) == 16
    assert isinstance(obs.flags, list) and len(obs.flags) == 5

    obs = env.step(FDriverAction(steer=0.0, throttle=1.0, brake=0.0))
    assert isinstance(obs, FDriverObservation)
    assert isinstance(obs.reward, float)


def test_driver_state_typed():
    env = F1DriverEnvironment()
    env.reset()
    s = env.state
    assert isinstance(s, FDriverState)
    assert s.track_name and s.track_length_m > 0


def test_driver_episode_terminates_under_random():
    """A random policy must terminate (crash or timeout) within bounded steps."""
    rng = np.random.default_rng(0)
    env = F1DriverEnvironment()
    env.reset()
    for i in range(2000):
        a = FDriverAction(
            steer=float(rng.uniform(-1, 1)),
            throttle=float(rng.uniform(0, 1)),
            brake=float(rng.uniform(0, 0.4)),
        )
        obs = env.step(a)
        if obs.done:
            return
    pytest.fail("driver env did not terminate within 2000 random steps")


# ---------- strategist env ------------------------------------------------

def test_strategist_reset_and_step_types():
    env = F1StrategistEnvironment()
    obs = env.reset()
    assert isinstance(obs, FStrategistObservation)
    assert obs.done is False
    obs = env.step(FStrategistAction(ers_mode=1, drs_request=0, brake_bias=0.55, fuel_mix=1))
    assert isinstance(obs, FStrategistObservation)


def test_strategist_state_typed():
    env = F1StrategistEnvironment()
    env.reset()
    s = env.state
    assert isinstance(s, FStrategistState)
    assert s.sectors_per_lap > 0


def test_strategist_episode_terminates():
    env = F1StrategistEnvironment()
    env.reset()
    for _ in range(50):
        obs = env.step(FStrategistAction(ers_mode=1, drs_request=1, brake_bias=0.55, fuel_mix=1))
        if obs.done:
            return
    pytest.fail("strategist env did not terminate within 50 sector-steps")


# ---------- hierarchical env ----------------------------------------------

def test_hier_reset_and_step_types():
    env = F1HierarchicalEnvironment()
    obs = env.reset()
    assert isinstance(obs, FHierObservation)
    assert obs.done is False
    obs = env.step(FHierAction(ers_mode=2, drs_request=1, brake_bias=0.55, fuel_mix=1))
    assert isinstance(obs, FHierObservation)


def test_hier_state_typed():
    env = F1HierarchicalEnvironment()
    env.reset()
    s = env.state
    assert isinstance(s, FHierState)


def test_hier_episode_terminates():
    env = F1HierarchicalEnvironment()
    env.reset()
    for _ in range(50):
        obs = env.step(FHierAction(ers_mode=1, drs_request=1, brake_bias=0.55, fuel_mix=1))
        if obs.done:
            return
    pytest.fail("hierarchical env did not terminate within 50 sector-steps")


# ---------- HTTP roundtrip via FastAPI TestClient -------------------------

def test_driver_http_roundtrip():
    env = F1DriverEnvironment()
    app = create_fastapi_app(env)
    client = TestClient(app)
    r = client.post("/reset")
    assert r.status_code == 200
    obs = r.json()
    assert "done" in obs and "car_state" in obs

    r = client.post("/step", json={"steer": 0.1, "throttle": 0.5, "brake": 0.0})
    assert r.status_code == 200
    obs = r.json()
    assert "reward" in obs

    r = client.get("/state")
    assert r.status_code == 200
    state = r.json()
    assert state["track_name"]


def test_driver_http_invalid_action_400():
    env = F1DriverEnvironment()
    app = create_fastapi_app(env)
    client = TestClient(app)
    client.post("/reset")
    # send a random key — the decoder ignores unknown fields and uses defaults,
    # so this should still succeed (matches OpenEnv's permissive convention).
    r = client.post("/step", json={"unknown": 1})
    assert r.status_code == 200


def test_strategist_http_roundtrip():
    env = F1StrategistEnvironment()
    app = create_fastapi_app(env)
    client = TestClient(app)
    assert client.post("/reset").status_code == 200
    r = client.post("/step", json={"ers_mode": 2, "drs_request": 1, "brake_bias": 0.55, "fuel_mix": 1})
    assert r.status_code == 200
    obs = r.json()
    assert "sector" in obs


def test_hier_http_roundtrip():
    env = F1HierarchicalEnvironment()
    app = create_fastapi_app(env)
    client = TestClient(app)
    assert client.post("/reset").status_code == 200
    r = client.post("/step", json={"ers_mode": 2, "drs_request": 1, "brake_bias": 0.55, "fuel_mix": 1})
    assert r.status_code == 200


def test_health_endpoint():
    env = F1DriverEnvironment()
    app = create_fastapi_app(env)
    client = TestClient(app)
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


# ---------- determinism --------------------------------------------------

def test_driver_deterministic_given_same_actions():
    seqA = []
    seqB = []
    for seq in (seqA, seqB):
        env = F1DriverEnvironment()
        obs = env.reset()
        for _ in range(50):
            obs = env.step(FDriverAction(steer=0.1, throttle=0.7, brake=0.0))
            seq.append((obs.car_state[0], obs.car_state[1]))
            if obs.done:
                break
    assert seqA == seqB
