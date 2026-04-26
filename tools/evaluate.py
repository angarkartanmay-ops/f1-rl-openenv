"""Evaluate a trained policy: run N laps, print the personal best and stats.

Usage:
    python -m tools.evaluate --driver runs/driver/latest.zip --laps 10
    python -m tools.evaluate --strategist runs/strategist/latest.zip --laps 5
    python -m tools.evaluate --pure-pursuit --laps 5     # baseline
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

import numpy as np

from envs.f1_driver_env.drivers import PurePursuitDriver, SB3PolicyDriver
from envs.f1_driver_env.models import FDriverAction
from envs.f1_driver_env.server.environment import F1DriverEnvironment
from envs.f1_strategist_env.gym_adapter import F1StrategistGym
from envs.f1_strategist_env.models import FStrategistAction
from envs.f1_strategist_env.server.environment import F1StrategistEnvironment


def evaluate_driver(driver, n_laps: int = 5) -> list[float]:
    env = F1DriverEnvironment()
    times: list[float] = []
    for lap in range(n_laps):
        obs = env.reset()
        done = False
        while not done:
            obs_vec = np.array(list(obs.car_state) + list(obs.lookahead) + list(obs.flags), dtype=np.float32)
            obs = env.step(driver.act(obs_vec))
            done = obs.done
        if obs.info.get("event") == "lap_complete":
            times.append(float(obs.info["lap_time_s"]))
            print(f"  lap {lap+1}: {obs.info['lap_time_s']:.2f}s")
        else:
            print(f"  lap {lap+1}: FAILED ({obs.info.get('event')})")
    return times


def evaluate_strategist(model_path: Path, n_laps: int = 5, driver_path: Path | None = None) -> list[float]:
    from stable_baselines3 import PPO
    if driver_path and driver_path.exists():
        d = PPO.load(str(driver_path))
        driver = SB3PolicyDriver(d)
    else:
        driver = PurePursuitDriver()
    env = F1StrategistGym(driver=driver)
    model = PPO.load(str(model_path))
    times: list[float] = []
    for lap in range(n_laps):
        obs, _ = env.reset()
        done = False
        info: dict = {}
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(a)
            done = term or trunc
        if info.get("event") == "lap_complete":
            times.append(float(info["lap_time_s"]))
            print(f"  lap {lap+1}: {info['lap_time_s']:.2f}s")
        else:
            print(f"  lap {lap+1}: FAILED ({info.get('event')})")
    return times


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--driver", type=Path, help="SB3 driver checkpoint")
    ap.add_argument("--strategist", type=Path, help="SB3 strategist checkpoint")
    ap.add_argument("--inner-driver", type=Path, help="Inner driver for strategist eval")
    ap.add_argument("--pure-pursuit", action="store_true", help="Evaluate the scripted baseline")
    ap.add_argument("--laps", type=int, default=5)
    args = ap.parse_args(argv)

    if args.pure_pursuit:
        print("=== Pure-pursuit baseline ===")
        times = evaluate_driver(PurePursuitDriver(), n_laps=args.laps)
    elif args.strategist:
        print(f"=== Strategist {args.strategist} ===")
        times = evaluate_strategist(args.strategist, n_laps=args.laps, driver_path=args.inner_driver)
    elif args.driver:
        from stable_baselines3 import PPO
        print(f"=== Driver {args.driver} ===")
        m = PPO.load(str(args.driver))
        times = evaluate_driver(SB3PolicyDriver(m), n_laps=args.laps)
    else:
        ap.error("must give --driver, --strategist, or --pure-pursuit")

    if times:
        print(f"\nlaps completed: {len(times)} / {args.laps}")
        print(f"best: {min(times):.2f}s  mean: {statistics.mean(times):.2f}s  std: {statistics.stdev(times) if len(times)>1 else 0:.2f}s")
    else:
        print("\nNo laps completed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
