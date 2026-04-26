# F1 Hierarchical RL — design notes

This document expands on the architecture summarized in [README.md](README.md).

## Why a custom simulator instead of live F1 2020 control?

F1 2020 exposes a rich UDP telemetry stream (`f1-2020-telemetry` library
parses it cleanly) but **no input API**. To close the loop you would need
vJoy / ViGEm to inject virtual gamepad inputs. That works, but it shackles
training to wall-clock time: an F1 lap is ~90 s, PPO needs ~10⁵ episodes,
which is years of training.

A 50-line bicycle-model simulator runs at ~3000 fps in Python on a laptop
and produces lap-time gradients that point in the right direction —
provided we calibrate it against real F1 2020 telemetry. So:

- **simulator** is the RL inner loop (fast, deterministic, reproducible)
- **F1 2020 telemetry** anchors the simulator's parameters and tracks
- the trained policy is *applicable* to F1 2020 via the same vJoy
  bridge if/when needed (out of scope for this 48-hour build)

## OpenEnv compliance

Each env follows the canonical [meta-pytorch/OpenEnv](https://github.com/meta-pytorch/OpenEnv) layout:

```
envs/<name>/
├── models.py                # @dataclass Action / Observation / State
├── client.py                # HTTPEnvClient subclass
└── server/
    ├── environment.py       # core.Environment subclass
    ├── app.py               # create_fastapi_app(env)
    └── Dockerfile
```

The `core/` package in this repo is a **vendored shim** with the same
public surface (`Environment`, `Action`, `Observation`, `State`,
`StepResult`, `HTTPEnvClient`, `create_fastapi_app`) so the project runs
without depending on the upstream pre-release. When OpenEnv stabilizes,
the shim is a one-line drop-in swap.

## Hierarchy

```
F1HierarchicalEnvironment
└── F1StrategistEnvironment   (one step = one sector, ~1/8 of a lap)
    └── F1DriverEnvironment   (one step = one physics tick, 50 ms)
        └── BicycleCar physics + Track geometry
```

The inner driver can be:

- a **scripted pure-pursuit controller** (default — no training required)
- an **SB3 PPO checkpoint** loaded from `F1_DRIVER_CHECKPOINT`

The strategist's discrete action choices (ERS mode, DRS request) propagate
into the driver's observation as one-hot flags, so even the scripted
driver can react to them — it speeds up when ERS is hot and lifts when
the strategist runs lean.

## Reward shaping

Two failure modes we hit during development:

1. **Stand-still local optimum.** With pure progress shaping, an agent that
   does nothing accumulates 0 reward, while one that moves and crashes
   gets a -50 penalty. PPO converges to "do nothing." Fixed by:
   - constant time pressure of −0.08 / tick (so doing nothing pays
     −320 over a 200 s timeout — strictly worse than crashing while
     trying)
   - mutually exclusive throttle/brake (single longitudinal axis), so
     "do nothing" is a measure-zero point in the action distribution

2. **Strategist with no signal to optimize.** With a too-conservative
   driver, ERS / DRS / brake-bias barely affect lap time and the reward
   gradient is buried in noise. Fixed by making the scripted driver's
   target speed scale with the strategist's ERS mode — high ERS lets the
   driver chase a higher cornering speed, so the choice has real
   consequences (and includes a real risk: ers_mode=2/3 crashes naive
   pure-pursuit on tight turns).

## Result on synthetic Silverstone

| | Lap time |
| --- | ---: |
| Pure-pursuit, no ERS, no DRS | 44.70 s |
| Pure-pursuit, ers=1, drs=on (naive) | 42.80 s |
| Pure-pursuit, ers=2/3 (naive) | crashes |
| **PPO strategist + pure-pursuit** | **39.25 s** |

Best lap during training: 39.05 s. Mean lap time across deciles dropped
from 42.24 s (decile 1) → 39.56 s (decile 10). Trained for 80,000 PPO
steps, ~14 minutes on a laptop CPU.

## What's next (out of scope for the finale)

- Train an SB3 driver with behavior cloning from pure-pursuit + PPO
  fine-tune (BC alone gets close but doesn't quite produce a stable
  driver — needs more data + larger MLP).
- Capture F1 2020 telemetry from the user's PC and rebuild the track
  centerlines from real game data (tooling already in place via
  `tools.capture_f1_2020` and `tools.build_track --from-capture`).
- vJoy bridge: take the trained strategist's per-sector ERS/DRS plan
  and apply it to a live F1 2020 lap, with the user driving.
