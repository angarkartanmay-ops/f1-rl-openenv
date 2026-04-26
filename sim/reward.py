"""Reward shaping for the F1 lap-time problem.

Two reward functions:
  - driver_reward: dense, encourages forward progress along the centerline
    while staying on track. Uses arc-length delta. Penalizes off-track and
    backwards motion.
  - lap_completion_reward: terminal bonus inversely proportional to lap time;
    in particular, beating the personal best is heavily rewarded.
"""

from __future__ import annotations


def driver_reward(
    progress_delta_m: float,
    lateral_offset_m: float,
    track_half_width_m: float,
    on_track: bool,
    speed_mps: float,
) -> float:
    """Per-step reward.

    progress_delta_m: arc-length gained this tick. Negative if going backwards.
    lateral_offset_m: |dist from centerline|. Used as a soft shaping term.
    """
    # Strong constant time pressure: doing nothing is always costly. This
    # breaks the 'stand still and time out' local optimum that pure
    # progress-based shaping admits.
    r = -0.08
    # forward progress is the dominant signal
    r += 0.10 * max(progress_delta_m, 0.0)
    # punish backwards motion harder
    r -= 0.20 * max(-progress_delta_m, 0.0)
    # gentle nudge to stay near racing line
    soft = max(0.0, abs(lateral_offset_m) - 0.4 * track_half_width_m)
    r -= 0.02 * soft
    if not on_track:
        r -= 0.4
    # speed bonus — encourages full throttle on straights
    r += 0.002 * speed_mps
    return float(r)


def lap_completion_reward(lap_time_s: float, personal_best_s: float | None) -> float:
    """Terminal reward when a full lap is completed.

    Reward is highly sensitive to lap time: 30 points per second saved versus
    a 50 s reference. This dwarfs the per-step shaping noise so the policy
    actually feels small lap-time differences.
    """
    reference = 50.0
    base = 100.0 + 30.0 * (reference - lap_time_s)  # always ~> 0 for any reasonable lap
    if personal_best_s is not None and lap_time_s < personal_best_s:
        bonus = 60.0 * (personal_best_s - lap_time_s)
        return float(base + 100.0 + bonus)
    return float(base)


def crash_reward() -> float:
    """Terminal reward when the agent crashes / leaves the track for too long."""
    return -50.0
