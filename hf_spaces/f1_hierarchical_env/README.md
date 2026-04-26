---
title: F1 Hierarchical RL Env
emoji: 🏎️
colorFrom: red
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: F1 lap-time optimizer — hierarchical RL OpenEnv environment
---

# F1 Hierarchical RL — OpenEnv Environment

Hierarchical RL environment for Formula 1 lap-time optimization. The strategist
chooses ERS / DRS / brake-bias / fuel-mix per sector; a frozen pure-pursuit
driver runs the steering/throttle/brake underneath.

Built for the **Meta PyTorch OpenEnv Hackathon × Scaler School of Technology**
Grand Finale, April 2026.

## Endpoints

| Method | Path | Body | Returns |
| --- | --- | --- | --- |
| `POST` | `/reset` | — | `FHierObservation` |
| `POST` | `/step` | `{ers_mode, drs_request, brake_bias, fuel_mix}` | `FHierObservation` |
| `GET` | `/state` | — | `FHierState` |
| `GET` | `/healthz` | — | `{status, env}` |

## Try it

```bash
curl -X POST https://<your-space-url>/reset

curl -X POST https://<your-space-url>/step \
     -H "content-type: application/json" \
     -d '{"ers_mode": 2, "drs_request": 1, "brake_bias": 0.55, "fuel_mix": 1}'
```

## Headline result

PPO strategist trained on synthetic Silverstone:

| | Lap time |
| --- | ---: |
| Pure-pursuit, no ERS, no DRS | 44.70 s |
| Pure-pursuit, ers=1, drs=on (naive) | 42.80 s |
| **PPO strategist + pure-pursuit driver** | **39.25 s** |

**12.2 % faster than baseline.** Source: [github.com](https://github.com/) — see project repo for code, training scripts, and tests.
