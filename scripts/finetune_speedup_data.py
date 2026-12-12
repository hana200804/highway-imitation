"""Fine-tune matched EXP-24 checkpoints with and without new SPEED_UP windows."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import ConcatDataset, DataLoader, Subset, WeightedRandomSampler

from hwil.config import Config, git_provenance, resolve_data_root, save_run_config
from hwil.dataset import WindowDataset, compute_file_sha256, load_dataset_config
from hwil.language import Instruction
from hwil.language_dataset import INSTRUCTIONS, LanguageWindowDataset, load_language_artifacts
from hwil.seeding import set_seed
from hwil.speedup_data import fixed_class_weights, speed_band
from hwil.split import load_split, parse_episode_int_id
from hwil.train import _train_epoch, load_checkpoint

if __package__:
    from .finetune_maneuver_ablation import load_training_subset
else:
    from finetune_maneuver_ablation import load_training_subset

REPO = Path(__file__).resolve().parents[1]
DATA_CONFIG = REPO / "configs" / "dataset_pixels_speedup.yaml"


def load_supplement(
    original: LanguageWindowDataset,
    original_dir: Path,
    supplement_dir: Path,
    config: Config,
    run: Config,
) -> tuple[LanguageWindowDataset, np.ndarray, Config]:
    """Load disjoint supplemental SPEED_UP windows matching the original oracle and vocabulary."""
    split_path = supplement_dir / "splits" / "split.json"
    split_hash = compute_file_sha256(split_path)
    split = load_split(split_path, dataset_dir=supplement_dir)
    original_split = load_split(original_dir / "splits" / "split.json")
    original_ids = {parse_episode_int_id(ep) for part in original_split.values() for ep in part}
    if any(parse_episode_int_id(ep) in original_ids for part in split.values() for ep in part):
        raise ValueError("Supplemental and original episode IDs overlap")

    tokenizer, annotations = load_language_artifacts(
        supplement_dir / "language", {**run, "data": config["data"]}, split_hash
    )
    annotation_settings = ("labelling", "paraphrases")
    if tokenizer.to_dict() != original.tokenizer.to_dict() or any(
        annotations[key] != original.language_config[key] for key in annotation_settings
    ):
        raise ValueError("Supplemental instructions must match the EXP-24 oracle and vocabulary")
    sequence = run["sequence"]
    windows = WindowDataset.from_split(
        supplement_dir,
        split["train"],
        history_frames=sequence["history_frames"],
        prediction_steps=sequence["prediction_steps"],
        max_neighbors=run["data"]["neighbors"],
        normalizer=original.normalizer,
        include_ego_speed=True,
    )
    data = LanguageWindowDataset(
        windows,
        supplement_dir / "language" / "train.npz",
        tokenizer,
        annotations,
        split="train",
        seed=run["seed"],
        instruction_dropout=run["language"]["instruction_dropout"],
    )
    assert windows.ego_speeds is not None
    speeds = windows.ego_speeds[:, 0].numpy()
    in_band = speed_band(speeds, config["speedup"]["anchor_mps"])
    indices = np.flatnonzero(in_band & (data.labels == INSTRUCTIONS.index(Instruction.SPEED_UP)))
    eligible_episodes = set(windows.raw_windows.episode_id[indices])
    if eligible_episodes != {parse_episode_int_id(ep) for ep in split["train"]}:
        raise ValueError("Each supplemental training episode must contribute an eligible window")
    details = {
        "data_version": config["data"]["version"],
        "split_sha256": split_hash,
        "train_episodes": split["train"],
        "eligible_windows": len(indices),
        "anchor_mps": config["speedup"]["anchor_mps"],
    }
    return data, indices, details


def fit_arm(
    initial: Path,
    original: LanguageWindowDataset,
    output: Path,
    settings: Config,
    supplement: LanguageWindowDataset,
    indices: np.ndarray,
) -> None:
    """Fine-tune one arm with optional supplemental SPEED_UP windows and fixed class weights."""
    model, checkpoint = load_checkpoint(initial)
    run = checkpoint["run_config"]
    seed = run["seed"]
    set_seed(seed)
    labels = original.labels
    data = original
    if indices.size:
        labels = np.concatenate((labels, supplement.labels[indices]))
        data = ConcatDataset([original, Subset(supplement, indices.tolist())])
    power = run["language"]["class_sampling_power"]
    weights = fixed_class_weights(original.labels, labels, power)
    sampler = WeightedRandomSampler(
        weights,
        settings["samples_per_epoch"],
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )
    loader = DataLoader(data, batch_size=settings["batch_size"], sampler=sampler)
    optimizer = AdamW(
        model.parameters(),
        lr=settings["learning_rate"],
        weight_decay=run["train"]["weight_decay"],
        betas=tuple(run["train"]["betas"]),
        eps=run["train"]["eps"],
    )
    counts = np.bincount(labels, minlength=len(INSTRUCTIONS))
    settings = {
        **settings,
        "training_seed": seed,
        "class_sampling_power": power,
        "window_counts": {label.value: int(counts[i]) for i, label in enumerate(INSTRUCTIONS)},
        "supplemental_sampling_probability": float(weights[len(original) :].sum() / weights.sum()),
        "optimizer": {key: run["train"][key] for key in ("weight_decay", "betas", "eps")},
    }
    output.mkdir(parents=True, exist_ok=True)
    save_run_config(settings, output, repo_dir=REPO)
    started = perf_counter()
    losses = []
    for epoch in range(1, settings["epochs"] + 1):
        original.set_epoch(epoch)
        supplement.set_epoch(epoch)
        loss = _train_epoch(model, loader, optimizer)
        if not np.isfinite(loss):
            raise FloatingPointError(f"Nonfinite training loss at epoch {epoch}")
        losses.append(loss)
        print(f"{output} epoch={epoch} train_loss={loss:.6f}", flush=True)
    checkpoint.pop("best_epoch", None)
    checkpoint.pop("val_metrics", None)
    checkpoint.update(
        model_state_dict=model.state_dict(),
        initial_git=checkpoint["git"],
        git=git_provenance(REPO),
        speedup_finetune=settings,
    )
    pending = output / "final.pt.partial"
    torch.save(checkpoint, pending)
    (output / "training.json").write_text(
        json.dumps(
            {
                "epoch_losses": losses,
                "updates": settings["epochs"] * len(loader),
                "wall_clock_seconds": perf_counter() - started,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    pending.replace(output / "final.pt")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = load_dataset_config(DATA_CONFIG)
    torch.set_num_threads(config["finetune"]["num_threads"])
    datasets = resolve_data_root() / "datasets"
    model, checkpoint = load_checkpoint(args.initial_checkpoint)
    del model
    original_dir = datasets / checkpoint["data_version"]
    original, episodes = load_training_subset(original_dir, checkpoint, None)
    supplement, indices, details = load_supplement(
        original,
        original_dir,
        datasets / config["data"]["version"],
        config,
        checkpoint["run_config"],
    )
    settings = {
        **config["finetune"],
        "initial_checkpoint_sha256": compute_file_sha256(args.initial_checkpoint),
        "original_data_version": checkpoint["data_version"],
        "original_split_sha256": checkpoint["split_file_sha256"],
        "original_train_episodes": episodes,
    }
    for arm in ("original", "with_gap"):
        output = args.output / arm
        if (output / "final.pt").is_file():
            continue
        extra = details if arm == "with_gap" else None
        fit_arm(
            args.initial_checkpoint,
            original,
            output,
            {**settings, "supplement": extra},
            supplement,
            indices if extra else indices[:0],
        )


if __name__ == "__main__":
    main()
