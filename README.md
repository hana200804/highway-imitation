# Imitation Learning Driving Policy on highway-env

Portfolio project for a **Machine Learning Engineer – E2E Driving and VLA** role.

A driving policy learns from an expert driver (highway-env's built-in IDM/MOBIL) to predict
future waypoints from a short history of observations. Waypoints are tracked by a PID
controller and evaluated closed-loop in the simulator.

## Plan

| Stage | Goal | Status |
|---|---|---|
| 1. Setup & API check | Colab + Google Drive, install gymnasium/highway-env, print versions and inspect the real env/config/action API | ⬜ |
| 2. Expert data | Roll out the IDM/MOBIL expert, record observations + ego state + future waypoints (ego frame), split train/val/test **by episode** | ⬜ |
| 3. Dataset & models | PyTorch `Dataset` with K past frames → N future waypoints (no future leakage); MLP baseline (1 frame) and small causal Transformer (K frames) | ⬜ |
| 4. Training | Seeded, config-driven training loop; save config with every checkpoint; compare open-loop metrics (ADE/FDE) | ⬜ |
| 5. Closed-loop eval | Waypoints → PID → (acceleration, steering) → env. Collision rate, distance, jerk, lane departures, and distribution shift (higher traffic density) | ⬜ |
| 6. Robustness & packaging | Failure-case analysis, invalid-output guards (NaN, non-physical trajectories, stale observations), latency, model export | ⬜ |

## Layout

```
src/            # all logic: dataset.py, models.py, train.py, controller.py, eval_closed_loop.py
notebooks/      # thin notebooks that only call src/ modules
configs/        # hyperparameter configs (YAML)
docs/           # notes, figures, failure-case analysis
```

Data, checkpoints and results are stored on Google Drive at
`/content/drive/MyDrive/highway-imitation/` (Colab sessions can reset), not in git.

## Principles

- **Reproducible:** fixed seeds; every hyperparameter in one config; config saved next to each checkpoint.
- **No leakage:** split by episode, never by frame; inputs contain only past information.
- **Verified API:** library versions and env API are checked in the installed version, not assumed.
