"""Train a waypoint policy with normalized L1 loss and validation ADE."""

import csv
from collections.abc import Mapping
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any, Protocol

import torch
from torch import Tensor, nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from hwil.config import Config, load_config, save_run_config
from hwil.data import load_data_config
from hwil.dataset import WindowDataset
from hwil.language import WordTokenizer
from hwil.language_dataset import LanguageWindowDataset
from hwil.metrics import ade, fde, l1_loss
from hwil.models import PixelPolicy, WaypointPolicy, build_model
from hwil.seeding import set_seed


class TargetNormalizer(Protocol):
    def denormalize_target(self, target: Tensor) -> Tensor: ...


def load_training_config(path: str | Path, overrides: Mapping[str, Any] | None = None) -> Config:
    """Load model, dataset, and base settings with nested overrides."""
    return load_data_config(path, overrides)


def _on_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    if device.type == "cpu":
        return batch
    return {
        key: value.to(device) if isinstance(value, Tensor) else value
        for key, value in batch.items()
    }


def _train_epoch(model: nn.Module, loader: DataLoader, optimizer: AdamW) -> float:
    model.train()
    device = next(model.parameters()).device
    loss_sum = 0.0
    samples = 0
    for batch in loader:
        batch = _on_device(batch, device)
        target = batch["target"]
        optimizer.zero_grad(set_to_none=True)
        loss = l1_loss(model(batch), target)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(target)
        samples += len(target)
    if samples == 0:
        raise ValueError("The training loader yielded no samples")
    return loss_sum / samples


@torch.inference_mode()
def evaluate_policy(
    model: nn.Module, loader: DataLoader, normalizer: TargetNormalizer | None = None
) -> dict[str, float]:
    """Evaluate in metres, with raw model outputs and targets when no normalizer is supplied."""
    model.eval()
    device = next(model.parameters(), torch.empty(0)).device
    loss_sum = ade_sum = fde_sum = 0.0
    samples = 0
    for batch in loader:
        batch = _on_device(batch, device)
        target = batch["target"]
        pred = model(batch)
        loss_sum += l1_loss(pred, target).item() * len(target)
        if normalizer is not None:
            pred = normalizer.denormalize_target(pred)
            target = normalizer.denormalize_target(target)
        ade_sum += ade(pred, target).item() * len(target)
        fde_sum += fde(pred, target).item() * len(target)
        samples += len(target)
    if samples == 0:
        raise ValueError("The evaluation loader yielded no samples")
    return {"loss": loss_sum / samples, "ade_m": ade_sum / samples, "fde_m": fde_sum / samples}


def train(
    config: Config,
    train_loader: DataLoader,
    val_loader: DataLoader,
    normalizer: TargetNormalizer,
    *,
    normalization_stats: Mapping[str, Any],
    run_dir: str | Path,
    repo_dir: str | Path = ".",
) -> Path:
    """Train and return the best checkpoint path.

    Build the training loader with train.batch_size from the effective config.
    Pass the fitted normalizer's JSON-compatible stats for the checkpoint. Seed
    any explicit loader generators when constructing the loaders.
    """
    settings = config["train"]
    if min(settings["epochs"], settings["patience"], settings["batch_size"]) < 1:
        raise ValueError("epochs, patience, and batch_size must be positive")
    if train_loader.batch_size not in (None, settings["batch_size"]):
        raise ValueError("The training loader batch size must match train.batch_size")
    data_version = config["data"]["version"]
    if not isinstance(data_version, str) or not data_version:
        raise ValueError("data.version must be a nonempty string")

    set_seed(config["seed"])
    device = torch.device(settings.get("device", "cpu"))
    model = build_model(config)
    dataset = train_loader.dataset
    if isinstance(model, PixelPolicy) and model.use_ego_speed:
        windows = dataset.windows if isinstance(dataset, LanguageWindowDataset) else dataset
        if not isinstance(windows, WindowDataset) or windows.ego_speeds is None:
            raise ValueError("Speed-conditioned training requires ego speed in each train window")
        model.fit_ego_speed_normalizer(
            windows.ego_speeds, std_floor=normalization_stats["std_floor"]
        )
    model.to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=settings["lr"],
        weight_decay=settings["weight_decay"],
        betas=tuple(settings["betas"]),
        eps=settings["eps"],
    )
    run_dir = Path(run_dir)
    snapshot_path = save_run_config(config, run_dir, repo_dir=repo_dir)
    snapshot = load_config(snapshot_path)
    checkpoint_path = run_dir / "best.pt"
    checkpoint = {
        "model_class": type(model).__name__,
        "model_config": {key: snapshot["config"][key] for key in ("model", "sequence")},
        "run_config": snapshot["config"],
        "normalization_stats": dict(normalization_stats),
        "data_version": data_version,
        "git": snapshot["git"],
    }
    if "split_file_sha256" in normalization_stats:
        checkpoint["split_file_sha256"] = normalization_stats["split_file_sha256"]
    if "versions" in config["data"]:
        checkpoint["data_versions"] = list(config["data"]["versions"])
    if "embedding_provenance" in config:
        checkpoint["embedding_provenance"] = config["embedding_provenance"]
    if config["model"].get("language"):
        if not isinstance(dataset, LanguageWindowDataset):
            raise ValueError("Language training requires a LanguageWindowDataset")
        checkpoint["tokenizer"] = dataset.tokenizer.to_dict()
    best_ade = float("inf")
    best_epoch = 0
    with (run_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["epoch", "train_loss", "val_loss", "val_ade_m", "val_fde_m", "epoch_seconds"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, settings["epochs"] + 1):
            start = perf_counter()
            if isinstance(dataset, LanguageWindowDataset):
                dataset.set_epoch(epoch)
            train_loss = _train_epoch(model, train_loader, optimizer)
            scores = evaluate_policy(model, val_loader, normalizer)
            metrics = {f"val_{name}": value for name, value in scores.items()}
            epoch_seconds = perf_counter() - start
            writer.writerow(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    **metrics,
                    "epoch_seconds": epoch_seconds,
                }
            )
            stream.flush()

            val_ade = metrics["val_ade_m"]
            if not isfinite(val_ade):
                raise FloatingPointError(f"Nonfinite validation ADE at epoch {epoch}")
            if val_ade < best_ade:
                best_ade, best_epoch = val_ade, epoch
                checkpoint.update(
                    model_state_dict=model.state_dict(), best_epoch=epoch, val_metrics=metrics
                )
                with TemporaryDirectory(dir=run_dir) as scratch_dir:
                    pending_path = Path(scratch_dir) / checkpoint_path.name
                    torch.save(checkpoint, pending_path)
                    pending_path.replace(checkpoint_path)
            if epoch - best_epoch >= settings["patience"]:
                break

    return checkpoint_path


def load_checkpoint(path: str | Path) -> tuple[WaypointPolicy, Config]:
    """Rebuild the policy in CPU evaluation mode and return it with the checkpoint payload."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(checkpoint["model_config"])
    settings = checkpoint["model_config"]["model"]
    if settings.get("language"):
        tokenizer = WordTokenizer.from_dict(checkpoint["tokenizer"])
        if (tokenizer.vocab_size, tokenizer.max_length) != (
            settings["instruction_vocab_size"],
            settings["instruction_max_length"],
        ):
            raise ValueError("Checkpoint tokenizer does not match the model dimensions")
    if type(model).__name__ != checkpoint["model_class"]:
        raise ValueError("The checkpoint model class does not match its model config")
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval(), checkpoint
