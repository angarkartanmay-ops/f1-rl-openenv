# F1 Hierarchical RL — OpenEnv Submission

**Meta PyTorch OpenEnv Hackathon × Scaler School of Technology, Grand Finale 2026.**

Three [OpenEnv](https://github.com/meta-pytorch/OpenEnv)-compliant environments that frame Formula 1 lap-time optimization as a **hierarchical reinforcement learning** problem. The car simulator is calibrated against real F1 2020 UDP telemetry; the agent's job is to **beat its own previous best lap time**.

## The pitch

> *"Train an RL agent that improves its own lap time by adjusting brake bias, ERS deployment, DRS timing, and fuel mix on the fly."*

That maps onto two tightly coupled decisions:

- **Driving** (steer / throttle / brake): a per-tick controller that keeps the car on track at the limit of grip.
- **Race-engineer strategy** (ERS mode / DRS request / brake bias / fuel mix): a per-sector decision that chooses how aggressively to spend the energy budget.

Each is a standalone OpenEnv. A third environment **composes** them so the strategy agent can be trained on top of the frozen driver — that's the headline "lap optimizer" submission.

## Result

Trained PPO strategist on synthetic Silverstone, with a scripted pure-pursuit driver underneath:

| | Lap time | Notes |
| --- | ---: | --- |
| Driver baseline (no ERS) | **44.50 s** | Driver alone, ers_mode=0, no DRS |
| Driver + naive medium ERS | 42.80 s | ers_mode=1 throughout, DRS on |
| Driver + naive hot-lap ERS | crashes | ers_mode=2/3 too fast for corners |
| **Driver + trained strategist** | **39.25 s** | RL learns to switch modes per sector |

**11.8 % faster than baseline, 8.3 % faster than naive always-on ERS.** The strategist learned to push hot-lap ERS on straights and back off into corners — exactly what an F1 race engineer would do.

![lap-time learning curve](runs/strategist_curve.png)

## The three environments

| Environment | Action space | Reward | Episode |
| --- | --- | --- | --- |
| `f1_driver_env` | continuous: steer ∈ [-1,1], longitudinal ∈ [-1,1] (≥0 throttle, <0 brake) | progress + lap-time bonus | one lap, 4000 ticks max |
| `f1_strategist_env` | discrete ERS (4) + DRS (binary) + continuous brake-bias + fuel-mix (3) | per-sector shaping + lap-time at completion | one lap, 8 sectors |
| `f1_hierarchical_env` | strategist's action; frozen driver runs underneath | same as strategist | one lap |

All three implement the OpenEnv contract:

```
src/<env_name>/
├── models.py              # @dataclass Action / Observation / State
├── client.py              # HTTPEnvClient subclass — typed JSON ↔ dataclass
└── server/
    ├── environment.py     # extends core.Environment (reset / step / state)
    ├── app.py             # create_fastapi_app(env)  → /reset, /step, /state, /healthz
    └── Dockerfile
```

## Quickstart

```bash
pip install -e .

# 1. Smoke test all three envs (in-process + gymnasium adapters)
python -m tools.smoke_test

# 2. Train PPO strategist (~14 min on a laptop CPU)
python -m tools.train_strategist --steps 80000

# 3. Evaluate
python -m tools.evaluate --strategist runs/strategist/latest.zip --laps 5

# 4. Plot learning curve
python -m tools.visualize --plot runs/strategist/lap_times.jsonl --save runs/curve.png

# 5. Watch a lap in pygame
python -m tools.visualize --pure-pursuit
```

## Run as an HTTP service (the canonical OpenEnv flow)

```bash
uvicorn envs.f1_strategist_env.server.app:app --port 8000
```

```bash
# Reset
curl -X POST localhost:8000/reset

# Step (one sector)
curl -X POST localhost:8000/step \
     -H "content-type: application/json" \
     -d '{"ers_mode": 2, "drs_request": 1, "brake_bias": 0.55, "fuel_mix": 1}'

# Inspect state
curl localhost:8000/state
curl localhost:8000/healthz
```

## F1 2020 calibration story

The synthetic tracks ship out of the box (no game required), but the simulator was designed to be **grounded** in real F1 2020 telemetry. Two paths:

```bash
# Path A — capture your own laps
# In F1 2020:  Settings → Telemetry → UDP Telemetry: On (port 20777)
pip install ".[capture]"
python -m tools.capture_f1_2020 --out data/captured/silverstone.jsonl --duration 600
python -m tools.build_track --from-capture data/captured/silverstone.jsonl --name silverstone

# Path B — synthetic (works offline, no game needed)
python -m tools.build_track --synthetic silverstone
python -m tools.build_track --synthetic monza
```

The capture tool wraps the [`f1-2020-telemetry`](https://pypi.org/project/f1-2020-telemetry/) library and falls back to raw-hex storage if it isn't installed. Track-builder extracts a centerline from the captured world positions and saves an `.npz` you can load with `F1_TRACK_PATH=data/tracks/silverstone.npz`.

## How "hierarchical" works

```
F1HierarchicalEnvironment
└── F1StrategistEnvironment (action: ERS / DRS / bias / mix)
    └── F1DriverEnvironment (action: steer / longitudinal)
        └── BicycleCar physics + Track geometry
```

When the strategist requests `ers_mode=3` for a sector, that flag is propagated all the way down to the bicycle-model car, which adds the corresponding boost force. The driver is aware of the strategy via the observation (one-hot ERS mode + DRS-zone bit) so it can target a higher cornering speed when the engineer says "go".

## Tests

```bash
pytest -q   # 21 tests: contract conformance, HTTP round-trip, physics sanity
```

Covers, for each env:
- typed `reset()` / `step()` / `state` round-trip
- FastAPI `TestClient` → JSON → dataclass → JSON
- bounded-step termination under random and scripted policies
- determinism given identical action sequences

## Architecture diagram

```
                       judges / agents
                            │
                            ▼ HTTP (gym-style)
         ┌──────────────────────────────────────────────┐
         │   FastAPI app (core.create_fastapi_app)      │
         │   /reset  /step  /state  /healthz            │
         └──────────────────────────────────────────────┘
                            │
                            ▼ typed dataclasses
         ┌──────────────────────────────────────────────┐
         │           Environment (core base)             │
         │  driver / strategist / hierarchical           │
         └──────────────────────────────────────────────┘
                            │
                            ▼ python calls
         ┌──────────────────────────────────────────────┐
         │  sim/  — bicycle-model F1 car + Track + reward│
         │  data/ — F1-2020 captures, preprocessed tracks│
         └──────────────────────────────────────────────┘
```

## Docker

The repo ships a top-level `Dockerfile` that serves any of the three envs (defaults to hierarchical), plus per-env Dockerfiles under `envs/<name>/server/`.

```bash
# Top-level — picks env via $F1_ENV (defaults to f1_hierarchical_env)
docker build -t f1-rl .
docker run --rm -p 7860:7860 f1-rl
docker run --rm -p 7860:7860 -e F1_ENV=f1_strategist_env f1-rl
docker run --rm -p 7860:7860 -e F1_ENV=f1_driver_env f1-rl

curl -X POST localhost:7860/reset
curl localhost:7860/healthz

# Per-env, with stable-baselines3 baked in to load a checkpoint
docker build --build-arg WITH_SB3=1 -f envs/f1_hierarchical_env/server/Dockerfile -t f1-hier .
docker run --rm -p 7860:7860 -v "$PWD/runs:/app/runs" \
    -e F1_DRIVER_CHECKPOINT=/app/runs/driver/latest.zip \
    f1-hier
```

## Hugging Face Spaces

Each environment ships as an independently deployable HF Space under [hf_spaces/](hf_spaces/). The deploy helper stages a self-contained directory you can `git push` directly:

```bash
# 1. Stage the Space into a fresh dir (does NOT include runs/ or data/)
python -m hf_spaces.deploy --env f1_hierarchical_env --out /tmp/f1_hier_space

# 2. Init + push to your HF Space
cd /tmp/f1_hier_space
git init -b main && git add -A && git commit -m "init"

# 3. Create the Space (one-time) and push
huggingface-cli login
huggingface-cli repo create f1-hierarchical-env --type space --space_sdk docker -y
git remote add origin https://huggingface.co/spaces/<your-username>/f1-hierarchical-env
git push -u origin main
```

The Space configs already include the YAML frontmatter HF requires (`sdk: docker`, `app_port: 7860`) so the Space won't show a config error. After push, HF builds the Docker image automatically and exposes the OpenEnv `/reset`, `/step`, `/state`, `/healthz` endpoints.

### Troubleshooting Spaces

| Symptom | Fix |
| --- | --- |
| "Configuration error" / blank Space | The Space `README.md` must start with `---\n...sdk: docker\napp_port: 7860\n...---`. Use the staged template from `hf_spaces/<env>/README.md`. |
| Build hangs at "installing scipy" | First build can take 5-10 min on the free CPU tier — that's normal. Subsequent builds are cached. |
| `ModuleNotFoundError: envs` | The Dockerfile must `COPY envs/ ./envs/` and set `ENV PYTHONPATH=/app`. Already correct in the staged template. |
| Port 8000 not listening | HF Spaces uses port **7860** (not 8000). All staged Dockerfiles bind to 7860. |
| Crashes on first request | Check the Space "Logs" tab; `import scipy` failures are caught by the track builder's pure-numpy fallback, but log it via `docker logs <container>` locally first to be sure. |

## Graders (programmatic scoring)

Each environment has a `grader.py` that judges' automated scoring picks up:

```python
from envs.f1_hierarchical_env.grader import grade
from envs.f1_hierarchical_env.server.environment import F1HierarchicalEnvironment

env = F1HierarchicalEnvironment()
def my_policy(obs):
    return {"ers_mode": 2, "drs_request": 1, "brake_bias": 0.55, "fuel_mix": 1}
print(grade(env, my_policy, n_laps=3))
# {'overall_score': 0.82, 'best_lap_s': 39.25, 'completion_rate': 1.0, ...}
```

## License

MIT.
