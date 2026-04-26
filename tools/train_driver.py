"""Train a PPO low-level driver on F1DriverGym."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from envs.f1_driver_env.gym_adapter import F1DriverGym


class LapTimeLogger(BaseCallback):
    """Captures lap-completion events and writes a JSONL log."""

    def __init__(self, out_path: Path, verbose: int = 0):
        super().__init__(verbose)
        self.out_path = out_path
        self.records: list[dict] = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            ev = info.get("event") if isinstance(info, dict) else None
            if ev == "lap_complete":
                rec = {
                    "step": int(self.num_timesteps),
                    "lap_time_s": float(info["lap_time_s"]),
                    "personal_best_s": float(info["personal_best_s"]) if info.get("personal_best_s") else None,
                }
                self.records.append(rec)
                if self.verbose:
                    print(f"  [lap] step={rec['step']:>7d}  lap_time={rec['lap_time_s']:.2f}s  pb={rec['personal_best_s']}")
        return True

    def _on_training_end(self) -> None:
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        with self.out_path.open("w") as fp:
            for r in self.records:
                fp.write(json.dumps(r) + "\n")


def make_env():
    return F1DriverGym()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--out-dir", type=Path, default=Path("runs/driver"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    venv = DummyVecEnv([make_env for _ in range(args.n_envs)])

    model = PPO(
        "MlpPolicy", venv,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=256,
        n_epochs=10,
        gamma=0.99, gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        seed=args.seed,
        verbose=1,
    )

    log_cb = LapTimeLogger(args.out_dir / "lap_times.jsonl", verbose=1)
    t0 = time.time()
    model.learn(total_timesteps=args.steps, callback=log_cb, progress_bar=False)
    print(f"[train_driver] {args.steps} steps in {time.time()-t0:.1f}s")

    out_model = args.out_dir / "latest.zip"
    model.save(out_model)
    print(f"[train_driver] saved {out_model}")

    # write a small summary
    if log_cb.records:
        best = min(r["lap_time_s"] for r in log_cb.records)
        print(f"[train_driver] best lap time during training: {best:.2f}s ({len(log_cb.records)} laps)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
