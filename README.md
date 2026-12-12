# Highway Driving with Language-Conditioned Imitation Learning

[Tiếng Việt](README.vi.md) · [Portfolio summary](docs/portfolio.md) · [Experiment log](docs/EXPERIMENTS.md) · [Inference contract](docs/io-contract.md)

A PyTorch project that learns highway-driving trajectories from IDM/MOBIL demonstrations in `highway-env`. It evaluates Behavior Cloning against DAgger in closed loop and tests instruction-conditioned driving from vehicle states and synthetic grayscale frames. Driving behavior is evaluated in simulation.

![Closed-loop replay of a Behavior Cloning Transformer rear-ending another vehicle](results/gifs/normal_100000_transformer_seed1.gif)

At step 15, the Transformer rear-ends another vehicle after its predicted waypoints pass a filter that checks ego kinematics alone. [Replay notes and other cases](results/gifs/README.md)

## Pipeline

```text
IDM/MOBIL demonstrations → episode-level splits → Behavior Cloning → DAgger for kinematics
5 observed frames [+ optional instruction] → policy → 10 ego-frame waypoints
  → SafetyLayer → Pure Pursuit steering + PID acceleration, or fallback braking
  → simulator action → next observation
```

The policy updates at 5 Hz and predicts a two-second trajectory. The Phase 10 instruction-conditioned variant combines five synthetic `160 × 64` grayscale frames, ego speed, and rule-normalized English commands. [Pipeline diagram](docs/figures/pipeline.png)

## Try the demos

| Demo | What you need |
| --- | --- |
| [v1.0 on Colab](https://colab.research.google.com/github/hana200804/highway-imitation/blob/v1.0/notebooks/demo_colab.ipynb) | CPU runtime. Loads the [v1.0 kinematics release](https://github.com/hana200804/highway-imitation/releases/tag/v1.0), with a quick-training fallback if the download returns HTTP 404. [Notebook guide](notebooks/README.md) |
| [Phase 10 on Colab](https://colab.research.google.com/github/hana200804/highway-imitation/blob/main/notebooks/demo_phase10_colab.ipynb) | CPU runtime and your compatible EXP-24 `best.pt` on mounted Google Drive. The checkpoint includes the train statistics and `word-canonical-v1` tokenizer. The demo compares correct and empty instructions on one scenario seed. [Setup and checkpoint requirements](docs/demo-phase10.md) |

## Three results

| Evaluation | Result and caveat |
| --- | --- |
| Open-loop waypoint error | On the held-out v1 set, average displacement error (ADE) was **0.1332 m** for the five-frame Transformer, **0.1739 m** for the one-frame MLP, and **0.2199 m** for constant velocity. The learned-model results are means across three training seeds. The comparison varies both architecture and history length, and measures prediction error on recorded inputs. [Open-loop results](results/open_loop_v1.md) |
| DAgger in closed loop | From Behavior Cloning to DAgger round 3, mean collision rates fell from **32.33% to 28.33%** in normal traffic and rose from **68.33% to 78.67%** in dense traffic. The comparison pairs 100 environment seeds per density and training seed, with substantial variation across the three training seeds. [DAgger results](results/dagger_v1.md) |
| EXP-24 instruction conditioning | In paired four-second tests in normal traffic, the checkpoint from training seed 0 completed **32/80** requested maneuvers with correct instructions, **19/80** with randomized instructions, and **21/80** with empty instructions. With correct instructions, right lane changes reached **0/20** and speed-ups **0/25**. A rule-based parser handles paraphrases. [EXP-24 results](results/language_pixels_v2.md) |

## Local quickstart

Install Python 3.12 and `uv`. The pinned PyTorch CPU build supports this setup on Linux and Windows.

```bash
git clone https://github.com/hana200804/highway-imitation.git
cd highway-imitation
uv venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt -e ".[dev]"
.venv/bin/python -m pytest -q
```

In Windows PowerShell, use `.\.venv\Scripts\python.exe` for both paths to Python. Data and checkpoints live under `HWIL_DATA_ROOT` (default `./data`). [Training and evaluation commands](README.vi.md#tái-lập-trên-linux-và-windows)
