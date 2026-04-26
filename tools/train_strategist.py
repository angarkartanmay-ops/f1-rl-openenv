"""Train a PPO strategist on top of a frozen pretrained driver.

If --driver is omitted, falls back to the scripted PurePursuitDriver, which
still gives the strategist a meaningful (if slower) inner controller.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from envs.f1_driver_env.drivers import PurePursuitDriver, SB3PolicyDriver
from envs.f1_strategist_env.gym_adapter import F1StrategistGym


class StrategistLapLogger(BaseCallback):
    def __init__(self, out_path: Path, verbose: int = 0):
        super().__init__(verbose)
        self.out_path = out_path
        self.records: list[dict] = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if isinstance(info, dict) and info.get("event") == "lap_complete":
                rec = {
                    "step": int(self.num_timesteps),
                    "lap_time_s": float(info["lap_time_s"]),
                    "personal_best_s": float(info["personal_best_s"]) if info.get("personal_best_s") else None,
                }
                self.records.append(rec)
                if self.verbose:
                    print(f"  [strat-lap] step={rec['step']:>7d}  lap={rec['lap_time_s']:.2f}s")
        return True

    def _on_training_end(self) -> None:
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        with self.out_path.open("w") as fp:
            for r in self.records:
                fp.write(json.dumps(r) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=80_000)
    ap.add_argument("--driver", type=Path, default=None, help="SB3 PPO checkpoint for inner driver")
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--out-dir", type=Path, default=Path("runs/strategist"))
    args = ap.parse_args(argv)

    if args.driver and args.driver.exists():
        model_d = PPO.load(str(args.driver))
        driver_factory = lambda: SB3PolicyDriver(model_d)
        print(f"[train_strategist] using SB3 driver from {args.driver}")
    else:
        driver_factory = lambda: PurePursuitDriver()
        print(f"[train_strategist] no --driver checkpoint; using PurePursuitDriver")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    venv = DummyVecEnv([(lambda: F1StrategistGym(driver=driver_factory())) for _ in range(args.n_envs)])

    model = PPO(
        "MlpPolicy", venv,
        learning_rate=5e-4,
        n_steps=512,
        batch_size=128,
        n_epochs=8,
        gamma=0.95,
        ent_coef=0.02,
        verbose=1,
    )

    cb = StrategistLapLogger(args.out_dir / "lap_times.jsonl", verbose=1)
    t0 = time.time()
    model.learn(total_timesteps=args.steps, callback=cb)
    print(f"[train_strategist] {args.steps} steps in {time.time()-t0:.1f}s")

    out_model = args.out_dir / "latest.zip"
    model.save(out_model)
    print(f"[train_strategist] saved {out_model}")
    if cb.records:
        best = min(r["lap_time_s"] for r in cb.records)
        print(f"[train_strategist] best lap during training: {best:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
