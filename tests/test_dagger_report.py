import csv
from pathlib import Path

import pytest
import torch

from hwil.dagger_report import write_dagger_report
from hwil.dagger_run import run_dagger
from hwil.split import save_split

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _ep_row(traffic: str, policy: str, train_seed: int | str, seed: int, crashed: bool) -> dict:
    return {
        "traffic": traffic,
        "policy": policy,
        "training_seed": train_seed,
        "seed": seed,
        "crashed": crashed,
        "distance_m": 250.0 if crashed else 620.0,
        "mean_speed_mps": 21.0,
        "mean_abs_jerk_mps3": 1.2 if crashed else 0.5,
        "off_road_steps": 0,
        "steps_survived": 60 if crashed else 150,
        "fallback_count": 3 if crashed else 0,
        "rejections": 3 if crashed else 0,
        "safety_checks": 56 if crashed else 146,
    }


def test_write_dagger_report_renders_paired_tables_csv_and_plot(tmp_path):
    data_root = tmp_path / "data"
    results_dir = tmp_path / "results"
    save_split(
        {"train": [0, 1, 2], "val": [3], "test": [4]},
        data_root / "datasets" / "v1" / "splits" / "split.json",
    )
    for seed, val_ade in ((0, 0.12), (1, 0.14)):
        ckpt_dir = data_root / "runs" / "transformer" / f"seed{seed}"
        ckpt_dir.mkdir(parents=True)
        torch.save({"val_metrics": {"val_ade_m": val_ade}}, ckpt_dir / "best.pt")

    baseline_rel = "eval/closed_loop/episodes.csv"
    baseline_path = data_root / baseline_rel
    baseline_path.parent.mkdir(parents=True)
    baseline_rows = [
        _ep_row("normal", "expert", "", 100000, False),
        _ep_row("normal", "transformer", 0, 100000, True),
        _ep_row("normal", "transformer", 0, 100001, True),
        _ep_row("normal", "transformer", 1, 100000, False),
        _ep_row("normal", "transformer", 1, 100001, False),
        _ep_row("dense", "transformer", 0, 100000, True),
        _ep_row("dense", "transformer", 0, 100001, False),
        _ep_row("dense", "transformer", 1, 100000, True),
        _ep_row("dense", "transformer", 1, 100001, True),
    ]
    with baseline_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(baseline_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(baseline_rows)

    provenance = {
        "git": {"commit": "abcdef1234567890", "dirty": False},
        "config": {"dagger": {"baseline_episodes": baseline_rel}},
        "evaluation": {
            "evaluation": {"seed_start": 100000, "episodes": 2, "training_seeds": [0, 1]}
        },
    }
    mid_episodes = [
        _ep_row(traffic, "transformer", 0, seed, traffic == "dense" and seed == 100000)
        for traffic in ("normal", "dense")
        for seed in (100000, 100001)
    ]
    final_episodes = [
        _ep_row("normal", "transformer", 0, 100000, False),  # fixed
        _ep_row("normal", "transformer", 0, 100001, True),  # still
        _ep_row("normal", "transformer", 1, 100000, False),
        _ep_row("normal", "transformer", 1, 100001, True),  # new crash
        _ep_row("dense", "transformer", 0, 100000, False),  # fixed
        _ep_row("dense", "transformer", 0, 100001, False),
        _ep_row("dense", "transformer", 1, 100000, True),  # still
        _ep_row("dense", "transformer", 1, 100001, False),  # fixed
    ]
    summaries = [
        {
            "iteration": 1,
            "beta": 0.5,
            "counts": {"kept": 2, "crash_episodes": 1},
            "windows_added": 20,
            "train_windows": 120,
            "training": [{"seed": 0, "val_ade_m": 0.115, "seconds": 10.0}],
            "collection_seconds": 5.0,
            "evaluation_seconds": 6.0,
            "seconds": 21.0,
            "episodes": mid_episodes,
        },
        {
            "iteration": 2,
            "beta": 0.25,
            "counts": {"kept": 2, "crash_episodes": 0},
            "windows_added": 22,
            "train_windows": 142,
            "training": [{"seed": 0, "val_ade_m": 0.112, "seconds": 11.0}],
            "collection_seconds": 5.5,
            "evaluation_seconds": 6.5,
            "seconds": 23.0,
            "episodes": mid_episodes,
        },
        {
            "iteration": 3,
            "beta": 0.125,
            "counts": {"kept": 2, "crash_episodes": 0},
            "windows_added": 24,
            "train_windows": 166,
            "training": [
                {"seed": 0, "val_ade_m": 0.110, "seconds": 12.0},
                {"seed": 1, "val_ade_m": 0.114, "seconds": 13.0},
            ],
            "collection_seconds": 6.0,
            "evaluation_seconds": 12.0,
            "seconds": 43.0,
            "episodes": final_episodes,
        },
    ]

    write_dagger_report(data_root, results_dir, provenance, summaries)

    csv_path = results_dir / "dagger_v1.csv"
    assert b"\r" not in csv_path.read_bytes()
    with csv_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 8
    assert rows[0]["iteration"] == "0" and rows[0]["train_windows"] == "100"
    assert rows[-1]["iteration"] == "3" and rows[-1]["train_windows"] == "166"

    md_text = (results_dir / "dagger_v1.md").read_text(encoding="utf-8")
    assert "| normal | 0 | 1 (100000) | 1 (100001) | 0 |" in md_text
    assert "| normal | 1 | 0 | 0 | 1 |" in md_text
    assert "| dense | 1 | 1 (100001) | 1 (100000) | 0 |" in md_text
    assert (results_dir / "figures" / "dagger_v1.png").stat().st_size > 1000


def test_run_dagger_validates_through_iteration_and_model_type(tmp_path):
    with pytest.raises(ValueError, match="--through-iteration"):
        run_dagger(CONFIGS / "dagger.yaml", tmp_path, tmp_path, through_iteration=0)
    mlp_dagger = tmp_path / "mlp_dagger.yaml"
    mlp_dagger.write_text(
        f"extends: {CONFIGS / 'dagger.yaml'}\nmodel:\n  type: mlp\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Transformer"):
        run_dagger(mlp_dagger, tmp_path, tmp_path, through_iteration=None)
