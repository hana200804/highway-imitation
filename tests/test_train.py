import csv
import sys
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

import hwil.train as trainer
from hwil.config import load_config
from hwil.metrics import ade, fde
from hwil.models import build_model
from scripts.train import main as train_cli

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
NORMALIZATION_STATS = {"target": {"mean": [6.0, -1.0], "std": [2.5, 4.0]}}


@pytest.mark.parametrize("custom_runs", [False, True])
def test_train_cli_rejects_an_existing_run_before_loading_data(tmp_path, monkeypatch, custom_runs):
    root = tmp_path / "data"
    monkeypatch.setenv("HWIL_DATA_ROOT", str(root))
    runs = tmp_path / "custom" if custom_runs else root / "runs"
    run = runs / "pixels" / "seed0"
    run.mkdir(parents=True)
    checkpoint = run / "best.pt"
    checkpoint.write_bytes(b"existing checkpoint")
    args = ["train.py", "--config", str(CONFIGS / "model_pixels.yaml"), "--seed", "0"]
    if custom_runs:
        args.extend(("--runs-dir", str(runs)))
    monkeypatch.setattr(sys, "argv", args)

    with pytest.raises(FileExistsError, match="Training run already exists"):
        train_cli()

    assert checkpoint.read_bytes() == b"existing checkpoint"


class AffineNormalizer:
    def denormalize_target(self, target):
        stats = NORMALIZATION_STATS["target"]
        return target * target.new_tensor(stats["std"]) + target.new_tensor(stats["mean"])


@pytest.fixture
def samples():
    generator = torch.Generator().manual_seed(12)
    mask = torch.rand(4, 5, 8, generator=generator) > 0.25
    mask[0, -1] = False
    ego = torch.randn(4, 5, 6, generator=generator)
    neighbors = torch.randn(4, 5, 8, 6, generator=generator).masked_fill(~mask[..., None], 0)
    targets = torch.randn(4, 10, 2, generator=generator)
    return [
        {
            "ego_hist": ego[i],
            "nbr_hist": neighbors[i],
            "nbr_mask": mask[i],
            "target": targets[i],
            "meta": {"episode_id": i, "t": 4, "timestamp": 0.8},
        }
        for i in range(4)
    ]


def _read_metrics(run_dir):
    with (run_dir / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)]


@pytest.mark.parametrize("model_type", ["mlp", "transformer"])
def test_train_overfits_and_restores_best_predictions(model_type, samples, tmp_path, monkeypatch):
    config = trainer.load_training_config(
        CONFIGS / f"model_{model_type}.yaml",
        {
            "model": {"dropout": 0.0} if model_type == "transformer" else {},
            "train": {"lr": 0.005, "batch_size": 4, "epochs": 100, "patience": 20},
            "data": {"version": "synthetic-v1"},
        },
    )
    loader = DataLoader(samples, batch_size=config["train"]["batch_size"])
    normalizer = AffineNormalizer()
    validation_predictions = []

    def capture_validation(module, args, output):
        if not module.training:
            validation_predictions.append(output.detach().clone())

    def build_with_hook(config):
        model = build_model(config)
        model.register_forward_hook(capture_validation)
        return model

    monkeypatch.setattr(trainer, "build_model", build_with_hook)
    path = trainer.train(
        config,
        loader,
        loader,
        normalizer,
        normalization_stats=NORMALIZATION_STATS,
        run_dir=tmp_path,
    )
    rows = _read_metrics(tmp_path)
    model, checkpoint = trainer.load_checkpoint(path)
    best_row = min(rows, key=lambda row: row["val_ade_m"])
    snapshot = load_config(tmp_path / "config.yaml")

    assert rows[-1]["train_loss"] < 0.2 * rows[0]["train_loss"]
    assert best_row["val_ade_m"] < 0.2 * rows[0]["val_ade_m"]
    assert all(row["epoch_seconds"] > 0 for row in rows)
    assert checkpoint["best_epoch"] == best_row["epoch"]
    assert checkpoint["val_metrics"] == {k: v for k, v in best_row.items() if k.startswith("val_")}
    assert checkpoint["model_class"] == type(model).__name__
    assert checkpoint["data_version"] == "synthetic-v1"
    assert checkpoint["normalization_stats"] == NORMALIZATION_STATS
    assert checkpoint["run_config"] == snapshot["config"] == config
    assert checkpoint["git"] == snapshot["git"]
    assert len(checkpoint["git"]["commit"]) == 40
    assert isinstance(checkpoint["git"]["dirty"], bool)
    assert config["sequence"] == {"history_frames": 5, "prediction_steps": 10, "dt": 0.2}
    assert "extends" not in config

    batch = next(iter(loader))
    assert not model.training
    with torch.no_grad():
        prediction = model(batch)
    torch.testing.assert_close(
        prediction, validation_predictions[checkpoint["best_epoch"] - 1], rtol=0, atol=0
    )
    prediction_m = normalizer.denormalize_target(prediction)
    target_m = normalizer.denormalize_target(batch["target"])
    assert best_row["val_ade_m"] == ade(prediction_m, target_m).item()
    assert best_row["val_fde_m"] == fde(prediction_m, target_m).item()


def test_early_stopping_on_tied_ade_and_reproducible_metrics(samples, tmp_path):
    config = trainer.load_training_config(
        CONFIGS / "model_mlp.yaml",
        {"train": {"lr": 0.0, "batch_size": 3, "epochs": 10, "patience": 2}},
    )
    train_loader = DataLoader(samples, batch_size=3, shuffle=True)
    val_loader = DataLoader(samples, batch_size=3)
    runs = []
    for name in ("first", "second"):
        run_dir = tmp_path / name
        path = trainer.train(
            config,
            train_loader,
            val_loader,
            AffineNormalizer(),
            normalization_stats=NORMALIZATION_STATS,
            run_dir=run_dir,
        )
        model, checkpoint = trainer.load_checkpoint(path)
        rows = _read_metrics(run_dir)
        assert [row["epoch"] for row in rows] == [1, 2, 3]
        assert checkpoint["best_epoch"] == 1
        runs.append(
            [{key: value for key, value in row.items() if key != "epoch_seconds"} for row in rows]
        )

        batch = next(iter(DataLoader(samples, batch_size=4)))
        with torch.no_grad():
            pred_m = AffineNormalizer().denormalize_target(model(batch))
        target_m = AffineNormalizer().denormalize_target(batch["target"])
        assert rows[0]["val_ade_m"] == pytest.approx(ade(pred_m, target_m).item())

    assert runs[0] == runs[1]
