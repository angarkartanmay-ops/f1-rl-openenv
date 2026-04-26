---
title: F1 Driver Env
emoji: 🏎️
colorFrom: gray
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: F1 low-level driving RL environment (steer / throttle / brake)
---

# F1 Driver — OpenEnv Environment

Low-level driving RL environment. One step = 50 ms physics tick. Agent
controls steering and a longitudinal axis (positive = throttle, negative =
brake). The strategy levers (ERS / DRS / brake-bias / fuel-mix) are held
constant during a driver-only episode (defaults: ers_mode=1, drs=on).

Built for the **Meta PyTorch OpenEnv Hackathon × Scaler School of Technology**.

## Endpoints

| Method | Path | Body | Returns |
| --- | --- | --- | --- |
| `POST` | `/reset` | — | `FDriverObservation` |
| `POST` | `/step` | `{steer, throttle, brake}` | `FDriverObservation` |
| `GET` | `/state` | — | `FDriverState` |
| `GET` | `/healthz` | — | `{status, env}` |

## Action schema

```json
{
  "steer":    0.0,    // -1..1   (negative = left, positive = right)
  "throttle": 1.0,    //  0..1
  "brake":    0.0     //  0..1
}
```
