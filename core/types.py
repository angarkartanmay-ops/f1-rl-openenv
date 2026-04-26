from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Action:
    """Marker base for environment actions. Subclass and add typed fields."""


@dataclass
class Observation:
    """Marker base for what an agent sees after step()/reset().

    Subclasses should add at minimum a numeric reward field (or rely on
    StepResult.reward) and a `done` flag.
    """
    done: bool = False
    reward: float = 0.0
    info: dict[str, Any] = field(default_factory=dict)


@dataclass
class State:
    """Marker base for environment-internal state surfaced via /state.

    Distinct from Observation: Observation is what the agent must condition
    on each step; State is metadata for inspection / debugging / logging.
    """
    episode_id: str = ""
    step_count: int = 0


@dataclass
class StepResult:
    """Container returned by HTTPEnvClient.step()/reset()."""
    observation: Observation
    reward: float
    done: bool
    info: dict[str, Any] = field(default_factory=dict)
