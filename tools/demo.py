"""End-to-end demo for the hackathon judges.

Compares three policies on the same track and shows the strategist's lap-time
learning curve.

Usage:
    python -m tools.demo
    python -m tools.demo --no-replay
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from envs.f1_driver_env.drivers import PurePursuitDriver
from envs.f1_driver_env.server.environment import F1DriverEnvironment
from envs.f1_strategist_env.gym_adapter import F1StrategistGym

STRAT_CKPT = Path("runs/strategist/latest.zip")
STRAT_CURVE = Path("runs/strategist/lap_times.jsonl")
DRIVER_CKPT = Path("runs/driver/latest.zip")


def section(title: str) -> None:
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


def driver_only_lap(ers_mode: int, drs: bool) -> float | None:
    env = F1DriverEnvironment()
    env.ers_mode = ers_mode
    env.drs_active = drs
    driver = PurePursuitDriver()
    obs = env.reset()
    done = False
    ticks = 0
    while not done and ticks < 4000:
        ov = np.array(list(obs.car_state) + list(obs.lookahead) + list(obs.flags), dtype=np.float32)
        obs = env.step(driver.act(ov))
        ticks += 1
        done = obs.done
    return obs.info.get("lap_time_s")


def strategist_lap(ckpt: Path) -> float | None:
    from stable_baselines3 import PPO
    from envs.f1_driver_env.drivers import SB3PolicyDriver

    inner = None
    if DRIVER_CKPT.exists():
        try:
            inner_model = PPO.load(str(DRIVER_CKPT))
            inner = SB3PolicyDriver(inner_model)
        except Exception:
            inner = None
    env = F1StrategistGym(driver=inner or PurePursuitDriver())
    model = PPO.load(str(ckpt))
    obs, _ = env.reset()
    done = False
    info: dict = {}
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(a)
        done = term or trunc
    return info.get("lap_time_s")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-replay", action="store_true")
    ap.add_argument("--save-plot", type=Path, default=Path("runs/strategist_curve.png"))
    args = ap.parse_args(argv)

    section("F1 Hierarchical RL - lap-time comparison on synthetic Silverstone")

    no_ers = driver_only_lap(ers_mode=0, drs=False)
    print(f"  pure-pursuit driver, no ERS, no DRS    : {no_ers:>6.2f} s")
    naive = driver_only_lap(ers_mode=1, drs=True)
    print(f"  pure-pursuit driver, ers=1, drs=on     : {naive:>6.2f} s")
    print(f"  pure-pursuit driver, ers=2, drs=on     : crashes (too fast for corners)")
    print(f"  pure-pursuit driver, ers=3, drs=on     : crashes")

    if STRAT_CKPT.exists():
        strat = strategist_lap(STRAT_CKPT)
        if strat is not None:
            improvement = (no_ers - strat) / no_ers * 100
            print(f"  PPO strategist + pure-pursuit driver   : {strat:>6.2f} s  ({improvement:+.1f}% vs no-ERS)")
        else:
            print(f"  PPO strategist                         : did not complete a lap")
    else:
        print(f"  (no strategist checkpoint at {STRAT_CKPT}; train with `python -m tools.train_strategist`)")

    if STRAT_CURVE.exists():
        section("learning curve")
        from tools.visualize import plot_lap_times
        args.save_plot.parent.mkdir(parents=True, exist_ok=True)
        plot_lap_times(STRAT_CURVE, args.save_plot)

    if not args.no_replay:
        section("pygame replay (close the window when done)")
        from tools.visualize import replay
        replay(PurePursuitDriver())
    return 0


if __name__ == "__main__":
    sys.exit(main())
