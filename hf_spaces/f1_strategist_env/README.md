---
title: F1 Strategist Env
emoji: 🏁
colorFrom: yellow
colorTo: red
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: F1 race-engineer RL environment (ERS / DRS / brake-bias / fuel)
---

# F1 Strategist — OpenEnv Environment

Race-engineer RL environment. One step = one track sector. The agent
chooses ERS mode, DRS request, brake bias, and fuel mix. A scripted
pure-pursuit driver does the steering and throttle/brake underneath.

Built for the **Meta PyTorch OpenEnv Hackathon × Scaler School of Technology**.

## Endpoints

| Method | Path | Body | Returns |
| --- | --- | --- | --- |
| `POST` | `/reset` | — | `FStrategistObservation` |
| `POST` | `/step` | `{ers_mode, drs_request, brake_bias, fuel_mix}` | `FStrategistObservation` |
| `GET` | `/state` | — | `FStrategistState` |
| `GET` | `/healthz` | — | `{status, env}` |

## Action schema

```json
{
  "ers_mode":    0,        // 0=off, 1=medium, 2=hotlap, 3=overtake
  "drs_request": 0,        // 0/1 — only effective in DRS zones
  "brake_bias":  0.55,     // 0.40..0.70  (0.55 ~ optimal)
  "fuel_mix":    1         // 0=lean, 1=standard, 2=rich
}
```
