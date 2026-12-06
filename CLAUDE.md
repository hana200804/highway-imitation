# Agent Working Rules (`highway-imitation`)

Portfolio project: **Language-Conditioned Imitation Learning for Highway Driving: from Behavior Cloning to DAgger** on `highway-env`.
Be honest about scope: this is a **language-conditioned driving policy** over structured simulator observations (`K=5` past frames -> `N=10` ego-frame waypoints -> safety layer -> pure-pursuit/PID controller), **not** a full VLA (no real camera/LiDAR vision, rule-based IDM/MOBIL expert).

## Environment & Execution
- **CPU-first local execution:** Python 3.12 managed with `uv`, virtual environment at `.venv` inside the worktree (`uv venv --python 3.12 && uv pip install -e ".[dev]"`).
- **Dependencies:** Pin package versions and use the CPU-only PyTorch wheel index. Keep each CPU training run under ~20 minutes and record real wall-clock times.
- **External data root:** Keep datasets and checkpoints outside git under `$HWIL_DATA_ROOT` (defaults to `./data` in code when unset). Commit only small summary tables and plots under `results/`.
- **Colab scope:** Use Google Colab **only** for the final Phase 8 demo notebook. All core data collection, training, evaluation, and benchmarks run locally on CPU.
- **Verify installed APIs first:** Always inspect the installed `gymnasium` and `highway-env` versions, env IDs, observation/action spaces, and IDM/MOBIL behavior before writing environment code. Never rely on memory or guess config keys.

## Repository Layout
- `src/hwil/`: Core Python package (`config`, `data`, `dataset`, `transforms`, `models`, `train`, `controller`, `safety`, `eval`, `dagger`, `language`, `export`).
- `scripts/`: Thin CLI entry points for every pipeline step.
- `configs/`: YAML experiment configs (all hyperparameters live here, never hardcoded).
- `tests/`: Automated `pytest` suite (coordinate round-trips, split disjointness, leakage assertions, tensor shapes, controller bounds, safety fallbacks, invalid-instruction rejection, `predict()` contract).
- `notebooks/`: Thin notebooks calling `src/hwil/` modules.
- `results/`: Small committed metrics tables and plots.
- `docs/`: `EXPERIMENTS.md`, API notes, contracts, and `docs/learning/` per-phase notes.

## Language Conventions
- **Vietnamese:** All documentation (`README.md`, everything under `docs/`, notebook markdown cells, and PR descriptions). Technical ML/driving terms (`ADE`, `FDE`, `DAgger`, `Behavior Cloning`, `ego frame`, `waypoint`) may stay in English.
- **English:** All source code, identifiers, code comments, docstrings, CLI help text, and git commit messages.

## Data Integrity, Reproducibility & Honesty
- **Zero leakage:** Split train/val/test strictly **by episode** (70/15/15), never by frame. Fit normalization statistics on the train split only and save them. Model inputs may contain past/current frames only (`K` history steps). Enforce with automated tests.
- **Self-contained runs:** Fix random seeds everywhere. Save the resolved YAML config, git commit hash, normalization stats, and dataset version alongside every checkpoint/output. Every reported table in `README.md` must map to an exact CLI command.
- **Honest reporting:** Actually execute runs and report real measurements (`mean ± std` across seeds where required, plus wall-clock time). Never invent, cherry-pick, or round up numbers. Log every experiment—including failed hypotheses and negative results—in `docs/EXPERIMENTS.md`.

## Git & Workflow Hygiene
- **Phase-by-phase delivery:** One branch per phase (`feat/0X-name`, `docs/0X-name`), reviewed via PR into `main` and integrated with a merge commit. Merge phases into `main` in order; independent pieces of the next phase (pure functions with their own tests) may be built in parallel on their own branch, but nothing that depends on unmerged work.
- **Quality gates:** Keep `ruff check .` and `pytest -q` green before finishing a task.
- **Commits:** Small English Conventional Commits (`feat:`, `fix:`, `test:`, `refactor:`, `docs:`, `exp:`, `chore:`, `ci:`), one logical change per commit (typically < 300 lines, pairing implementation with tests). Explain *why* in the commit body when non-obvious.
- **Safe staging & history:** Stage explicit file paths only (`git add <path>`; never `git add -A` or `git add .`). Never rewrite published history—use follow-up `fix:` commits instead.
