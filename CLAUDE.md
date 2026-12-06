# Working rules for this project

The user is new to ML: knows basic Python, not yet fluent in PyTorch. Goal: a portfolio project
for a "Machine Learning Engineer – E2E Driving and VLA" application. See README.md for the plan.

- Explanations in **Vietnamese**; code and comments in **English**.
- Work **one stage at a time**, only the stage the user asks for. Do not build ahead.
- Each stage delivers: (1) short explanation of what and why, (2) code cell by cell,
  (3) how to verify it ran correctly, (4) 2–3 likely interview questions with answer hints.
- Runs on **Google Colab** (T4 GPU or CPU). Persist data/checkpoints/results to
  `/content/drive/MyDrive/highway-imitation/`.
- Use gymnasium + highway-env. **Before writing env code, print installed versions and inspect
  the real API** (env ids, config keys, action types). Follow the installed version, not memory.
- Reproducible: fixed seeds, all hyperparameters in one config dict/YAML, config saved with
  every checkpoint.
- No leakage: split train/val/test **by episode**, never by frame; no future info in inputs.
- Logic lives in `src/` (dataset.py, models.py, train.py, controller.py, eval_closed_loop.py);
  notebooks only call these modules. Every step has a quick check cell (assert shapes, plot one sample).
- When the user pastes an error: find the root cause first, then fix.
