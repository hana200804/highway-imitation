"""Evaluate checkpoint policies and a constant-velocity baseline on held-out windows."""

from collections.abc import Mapping
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from hwil.config import Config
from hwil.dataset import Normalizer, WindowDataset, compute_file_sha256
from hwil.split import load_split
from hwil.train import evaluate_policy, load_checkpoint

EVAL_SPLITS = ("val", "test")


class ConstantVelocityPolicy(nn.Module):
    """Extrapolate the last ego-frame velocity over uniformly spaced future times."""

    def __init__(self, prediction_steps: int, dt: float) -> None:
        super().__init__()
        self.prediction_steps = prediction_steps
        self.dt = dt

    def forward(self, batch: Mapping[str, Tensor]) -> Tensor:
        velocity = batch["ego_hist"][:, -1, 4:6]
        horizons = (
            torch.arange(1, self.prediction_steps + 1, dtype=velocity.dtype, device=velocity.device)
            * self.dt
        )
        return velocity[:, None, :] * horizons[None, :, None]


def score_splits(
    model: nn.Module, loaders: Mapping[str, DataLoader], normalizer: Normalizer | None
) -> dict[str, float]:
    """Measure ADE and FDE in metres on validation and test windows."""
    metrics = {}
    for name in EVAL_SPLITS:
        scores = evaluate_policy(model, loaders[name], normalizer)
        metrics.update({f"{name}_{key}": scores[key] for key in ("ade_m", "fde_m")})
    return metrics


def _held_out_loaders(
    config: Config, data_root: Path, normalizer: Normalizer | None
) -> tuple[dict[str, DataLoader], str]:
    version = config["data"]["version"]
    dataset_dir = data_root / "datasets" / version
    split_path = dataset_dir / "splits" / "split.json"
    split_hash = compute_file_sha256(split_path)
    if normalizer is not None and (
        normalizer.data_version != version or normalizer.split_file_sha256 != split_hash
    ):
        raise ValueError("Checkpoint normalizer does not match the selected dataset and split.json")

    split = load_split(split_path)
    sequence = config["sequence"]
    loaders = {}
    for name in EVAL_SPLITS:
        dataset = WindowDataset.from_split(
            dataset_dir,
            split[name],
            history_frames=sequence["history_frames"],
            prediction_steps=sequence["prediction_steps"],
            max_neighbors=config["data"]["neighbors"],
            normalizer=normalizer,
        )
        loaders[name] = DataLoader(dataset, batch_size=config["dataset"]["batch_size"])
    return loaders, split_hash


def score_checkpoint(path: str | Path, data_root: Path) -> dict[str, float]:
    """Evaluate the saved model using its saved normalizer and original split."""
    model, checkpoint = load_checkpoint(path)
    config = checkpoint["run_config"]
    torch.set_num_threads(config["train"]["num_threads"])
    normalizer = Normalizer.from_dict(checkpoint["normalization_stats"])
    if (normalizer.data_version, normalizer.split_file_sha256) != (
        checkpoint["data_version"],
        checkpoint["split_file_sha256"],
    ):
        raise ValueError("Checkpoint data provenance does not match its saved normalizer")
    loaders, _ = _held_out_loaders(config, data_root, normalizer)
    return score_splits(model, loaders, normalizer)


def score_constant_velocity(config: Config, data_root: Path) -> tuple[dict[str, float], str]:
    """Evaluate constant velocity directly on the unnormalized held-out windows."""
    loaders, split_hash = _held_out_loaders(config, data_root, None)
    sequence = config["sequence"]
    model = ConstantVelocityPolicy(sequence["prediction_steps"], sequence["dt"])
    return score_splits(model, loaders, None), split_hash
