from __future__ import annotations

import dataclasses
from typing import Any, Generic, TypeVar

from .types import Action, Observation, State, StepResult

A = TypeVar("A", bound=Action)
O = TypeVar("O", bound=Observation)


class HTTPEnvClient(Generic[A, O]):
    """Client side of an OpenEnv environment served over HTTP.

    Subclasses override _step_payload, _parse_observation, and (optionally)
    _parse_state to map between typed dataclasses and JSON.
    """

    def __init__(self, base_url: str = "http://localhost:8000", timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self._timeout = timeout
        try:
            import httpx  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError("httpx is required: pip install httpx") from exc
        self._client = httpx.Client(timeout=timeout)

    # ---- override these in subclasses ----------------------------------

    def _step_payload(self, action: A) -> dict[str, Any]:
        if dataclasses.is_dataclass(action):
            return dataclasses.asdict(action)
        raise NotImplementedError

    def _parse_observation(self, payload: dict[str, Any]) -> O:
        raise NotImplementedError

    def _parse_state(self, payload: dict[str, Any]) -> State:
        return State(
            episode_id=payload.get("episode_id", ""),
            step_count=payload.get("step_count", 0),
        )

    # ---- public API ----------------------------------------------------

    def reset(self) -> StepResult:
        r = self._client.post(f"{self.base_url}/reset")
        r.raise_for_status()
        return self._to_step_result(r.json())

    def step(self, action: A) -> StepResult:
        r = self._client.post(f"{self.base_url}/step", json=self._step_payload(action))
        r.raise_for_status()
        return self._to_step_result(r.json())

    def state(self) -> State:
        r = self._client.get(f"{self.base_url}/state")
        r.raise_for_status()
        return self._parse_state(r.json())

    def close(self) -> None:
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _to_step_result(self, payload: dict[str, Any]) -> StepResult:
        obs = self._parse_observation(payload)
        return StepResult(
            observation=obs,
            reward=float(payload.get("reward", obs.reward if hasattr(obs, "reward") else 0.0)),
            done=bool(payload.get("done", obs.done if hasattr(obs, "done") else False)),
            info=payload.get("info", {}),
        )
