"""Pygame top-down replay + matplotlib lap-time curve.

Usage:
    python -m tools.visualize --driver runs/driver/latest.zip --strategist runs/strategist/latest.zip
    python -m tools.visualize --pure-pursuit          # baseline replay
    python -m tools.visualize --plot runs/driver/lap_times.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from envs.f1_driver_env.drivers import PurePursuitDriver, SB3PolicyDriver
from envs.f1_driver_env.gym_adapter import F1DriverGym
from envs.f1_driver_env.models import FDriverAction
from envs.f1_driver_env.server.environment import F1DriverEnvironment


# ---- training-curve plot ---------------------------------------------------

def plot_lap_times(path: Path, out_path: Path | None = None) -> None:
    import matplotlib
    if out_path:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    records = [json.loads(l) for l in path.open()]
    if not records:
        print(f"[plot] no records in {path}")
        return
    steps = [r["step"] for r in records]
    laps = [r["lap_time_s"] for r in records]
    pbs = []
    cur_pb = math.inf
    for lt in laps:
        cur_pb = min(cur_pb, lt)
        pbs.append(cur_pb)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(steps, laps, s=8, alpha=0.4, label="lap time")
    ax.plot(steps, pbs, color="red", lw=2, label="personal best")
    ax.set_xlabel("training steps")
    ax.set_ylabel("lap time (s)")
    ax.set_title(f"lap-time learning curve ({len(records)} laps)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    if out_path:
        fig.savefig(out_path, dpi=120, bbox_inches="tight")
        print(f"[plot] saved {out_path}")
    else:
        plt.show()


# ---- pygame replay --------------------------------------------------------

def replay(driver, track_color=(80, 80, 80), max_seconds: float = 60.0, window: int = 800) -> None:
    """Top-down lap replay until the agent crashes or finishes."""
    import pygame

    env = F1DriverEnvironment()
    track = env.track
    margin = 60

    cl = track.centerline
    bbox = (cl[:, 0].min(), cl[:, 1].min(), cl[:, 0].max(), cl[:, 1].max())
    span = max(bbox[2] - bbox[0], bbox[3] - bbox[1])
    scale = (window - 2 * margin) / span

    def world_to_screen(p):
        x = (p[0] - bbox[0]) * scale + margin
        y = window - ((p[1] - bbox[1]) * scale + margin)
        return int(x), int(y)

    pygame.init()
    screen = pygame.display.set_mode((window, window))
    pygame.display.set_caption("F1 Hierarchical RL — lap replay")
    font = pygame.font.SysFont("consolas", 16)
    clock = pygame.time.Clock()

    # draw track once
    bg = pygame.Surface((window, window))
    bg.fill((20, 20, 25))
    edge_left = []
    edge_right = []
    for i in range(len(cl)):
        cx, cy = cl[i]
        h = track.headings[i]
        nx, ny = -math.sin(h), math.cos(h)
        edge_left.append((cx + 0.5 * track.width * nx, cy + 0.5 * track.width * ny))
        edge_right.append((cx - 0.5 * track.width * nx, cy - 0.5 * track.width * ny))
    pygame.draw.polygon(bg, (60, 60, 70), [world_to_screen(p) for p in edge_left + edge_right[::-1]])
    pygame.draw.lines(bg, (180, 180, 200), True, [world_to_screen(p) for p in cl], 1)
    # DRS zones in green
    for a, b in track.drs_zones:
        idxs = [i for i in range(len(cl)) if a <= track.cum_dist[i] <= b]
        if idxs:
            pygame.draw.lines(bg, (0, 200, 0), False, [world_to_screen(cl[i]) for i in idxs], 3)

    obs = env.reset()
    car_trail: list[tuple[int, int]] = []
    t = 0.0
    running = True
    while running and t < max_seconds:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False

        obs_vec = np.array(list(obs.car_state) + list(obs.lookahead) + list(obs.flags), dtype=np.float32)
        action = driver.act(obs_vec)
        obs = env.step(action)
        cs = env._car_state
        car_pos = world_to_screen((cs.x, cs.y))
        car_trail.append(car_pos)
        if len(car_trail) > 600:
            car_trail = car_trail[-600:]

        screen.blit(bg, (0, 0))
        if len(car_trail) > 2:
            pygame.draw.lines(screen, (240, 200, 0), False, car_trail, 2)
        pygame.draw.circle(screen, (255, 80, 80), car_pos, 5)

        info_lines = [
            f"track: {track.name}   length: {track.total_length:.0f} m",
            f"speed: {cs.v * 3.6:>5.0f} km/h    progress: {obs.lap_progress * 100:>5.1f}%",
            f"ers: {cs.ers_energy:.2f} MJ   fuel: {cs.fuel_kg:.1f} kg   gear bias: {cs.brake_bias:.2f}",
            f"ers_mode: {cs.ers_mode}   drs: {'ON' if cs.drs_active else 'off'}    fuel_mix: {cs.fuel_mix}",
            f"lap_time: {cs.lap_time:.2f} s",
        ]
        for i, line in enumerate(info_lines):
            screen.blit(font.render(line, True, (220, 220, 220)), (15, 15 + i * 18))

        pygame.display.flip()
        clock.tick(40)
        t += 1 / 40

        if obs.done:
            ev = obs.info.get("event", "?")
            print(f"[replay] terminated: event={ev}, info={obs.info}")
            # hold the screen for 3 sec then exit
            pygame.time.wait(2500)
            running = False

    pygame.quit()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--driver", type=Path, help="SB3 PPO checkpoint for the driver")
    ap.add_argument("--pure-pursuit", action="store_true", help="Use scripted driver instead")
    ap.add_argument("--plot", type=Path, help="Plot training curves from a lap_times.jsonl file")
    ap.add_argument("--save", type=Path, help="If set with --plot, save figure here instead of showing")
    args = ap.parse_args(argv)

    if args.plot:
        plot_lap_times(args.plot, args.save)
        return 0

    if args.driver and args.driver.exists():
        from stable_baselines3 import PPO
        model = PPO.load(str(args.driver))
        driver = SB3PolicyDriver(model)
        print(f"[replay] using PPO driver from {args.driver}")
    else:
        driver = PurePursuitDriver()
        print(f"[replay] using PurePursuitDriver (baseline)")

    replay(driver)
    return 0


if __name__ == "__main__":
    sys.exit(main())
