from __future__ import annotations

import dataclasses
from typing import Any

from .types import Action, Observation, State


class Environment:
    """Base class for OpenEnv environments.

    Subclasses must implement reset() and step(). The state property is
    optional but recommended.
    """

    def reset(self) -> Observation:
        raise NotImplementedError

    def step(self, action: Action) -> Observation:
        raise NotImplementedError

    @property
    def state(self) -> State:
        return State()

    @property
    def action_class(self) -> type[Action]:
        """Returns the concrete Action dataclass this env consumes.

        Used by create_fastapi_app to decode JSON payloads into a typed
        Action. Override in subclasses.
        """
        return Action


def _to_dict(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _to_dict(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        return {k: _to_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_dict(x) for x in obj]
    return obj


def create_fastapi_app(env: Environment):
    """Wrap an Environment in a FastAPI app exposing /reset, /step, /state.

    POST /reset -> Observation as JSON
    POST /step  -> body decoded into env.action_class, returns Observation as JSON
    GET  /state -> State as JSON
    """
    try:
        from fastapi import FastAPI, HTTPException
    except ImportError as exc:
        raise RuntimeError(
            "fastapi is required to serve an OpenEnv environment. "
            "Install with `pip install fastapi uvicorn`."
        ) from exc

    app = FastAPI(title=env.__class__.__name__)
    action_cls = env.action_class

    @app.post("/reset")
    def reset() -> dict[str, Any]:
        obs = env.reset()
        return _to_dict(obs)

    @app.post("/step")
    def step(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            action = _decode_action(action_cls, payload)
        except (TypeError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=f"bad action: {exc}")
        obs = env.step(action)
        return _to_dict(obs)

    @app.get("/state")
    def state() -> dict[str, Any]:
        return _to_dict(env.state)

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok", "env": env.__class__.__name__}

    return app


def _decode_action(action_cls: type[Action], payload: dict[str, Any]) -> Action:
    """Best-effort JSON -> dataclass for action types."""
    if not dataclasses.is_dataclass(action_cls):
        raise TypeError(f"action_class {action_cls} is not a dataclass")
    field_names = {f.name for f in dataclasses.fields(action_cls)}
    kwargs = {k: v for k, v in payload.items() if k in field_names}
    return action_cls(**kwargs)
