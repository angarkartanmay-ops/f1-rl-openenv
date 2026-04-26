"""Behavior-clone an MLP from pure-pursuit demonstrations, save as SB3 PPO weights.

PPO training from scratch on this env hits a 'stand still' local optimum
because the cost-of-crashing dominates the cost-of-doing-nothing in early
exploration. Bootstrapping the policy from a scripted controller's
(obs, action) demonstrations puts it in a region where lap completion is
already nearly within reach, after which PPO fine-tuning improves on it.

Usage:
    python -m tools.bc_pretrain --laps 30 --out runs/driver/bc_init.zip
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from envs.f1_driver_env.drivers import PurePursuitDriver
from envs.f1_driver_env.gym_adapter import F1DriverGym


def collect_demos(n_laps: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Run pure-pursuit and record (obs, action) pairs."""
    env = F1DriverGym()
    driver = PurePursuitDriver()
    xs, ys = [], []
    completed = 0
    while completed < n_laps:
        obs, _ = env.reset()
        done = False
        while not done:
            a = driver.act(obs)
            # encode action to 2D [steer, longitudinal]
            longitudinal = a.throttle - a.brake  # in [-1, 1]
            a_vec = np.array([a.steer, longitudinal], dtype=np.float32)
            xs.append(obs.copy())
            ys.append(a_vec)
            obs, r, term, trunc, info = env.step(a_vec)
            done = term or trunc
        if info.get("event") == "lap_complete":
            completed += 1
    print(f"[bc] collected {len(xs)} (obs, action) pairs across {completed} laps")
    return np.stack(xs).astype(np.float32), np.stack(ys).astype(np.float32)


def train_bc(X: np.ndarray, Y: np.ndarray, epochs: int = 30, batch: int = 256, lr: float = 1e-3) -> nn.Module:
    """Train a small MLP to imitate the demonstrations."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    obs_dim, act_dim = X.shape[1], Y.shape[1]
    # No tanh on the final layer — must match SB3 MlpPolicy.action_net (raw linear).
    net = nn.Sequential(
        nn.Linear(obs_dim, 64), nn.Tanh(),
        nn.Linear(64, 64), nn.Tanh(),
        nn.Linear(64, act_dim),
    ).to(device)
    opt = optim.Adam(net.parameters(), lr=lr)
    Xt = torch.from_numpy(X).to(device)
    Yt = torch.from_numpy(Y).to(device)
    n = len(X)
    for ep in range(epochs):
        idx = torch.randperm(n, device=device)
        ep_loss = 0.0
        nb = 0
        for i in range(0, n, batch):
            j = idx[i:i + batch]
            pred = net(Xt[j])
            loss = ((pred - Yt[j]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            ep_loss += float(loss); nb += 1
        if (ep + 1) % 5 == 0:
            print(f"  bc epoch {ep+1:>2d}  loss={ep_loss/nb:.5f}")
    return net


def transfer_to_ppo(net: nn.Module, save_path: Path) -> None:
    """Initialize an SB3 PPO model and copy BC MLP weights into the policy MLP."""
    venv = DummyVecEnv([lambda: F1DriverGym()])
    model = PPO("MlpPolicy", venv, verbose=0,
                policy_kwargs=dict(net_arch=[64, 64]))
    # SB3 default MlpPolicy: features_extractor (Flatten) + mlp_extractor.policy_net + action_net
    bc_layers = [m for m in net if isinstance(m, nn.Linear)]  # 3 linears
    policy_net = model.policy.mlp_extractor.policy_net  # Sequential with Linear, Tanh, Linear, Tanh
    pol_layers = [m for m in policy_net if isinstance(m, nn.Linear)]
    # Copy first two linears
    with torch.no_grad():
        for src, dst in zip(bc_layers[:2], pol_layers[:2]):
            dst.weight.copy_(src.weight)
            dst.bias.copy_(src.bias)
        # Copy final layer to action_net
        action_net = model.policy.action_net
        action_net.weight.copy_(bc_layers[2].weight)
        action_net.bias.copy_(bc_layers[2].bias)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(save_path))
    print(f"[bc] PPO checkpoint with BC-initialized weights saved to {save_path}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--laps", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--out", type=Path, default=Path("runs/driver/bc_init.zip"))
    args = ap.parse_args(argv)

    X, Y = collect_demos(n_laps=args.laps)
    net = train_bc(X, Y, epochs=args.epochs)
    transfer_to_ppo(net, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
