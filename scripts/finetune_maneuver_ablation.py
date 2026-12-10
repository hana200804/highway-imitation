"""Fine-tune two matched Phase 10 policies with and without extra rare-maneuver sampling."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, WeightedRandomSampler

from hwil.config import git_provenance, save_run_config
from hwil.dataset import Normalizer, WindowDataset, compute_file_sha256
from hwil.language import Instruction
from hwil.language_dataset import INSTRUCTIONS, LanguageWindowDataset, load_language_artifacts
from hwil.seeding import set_seed
from hwil.split import EpisodeId, load_split, parse_episode_int_id
from hwil.train import _train_epoch, load_checkpoint

REPO = Path(__file__).resolve().parents[1]
TARGETS = (Instruction.LANE_RIGHT, Instruction.SPEED_UP)
SUBSET_SEED = 42
BATCH_SIZE = 64
SAMPLES_PER_EPOCH = 4096
EPOCHS = 2
LEARNING_RATE = 0.0001
EXTRA_WEIGHT = 4.0


def load_training_subset(
    dataset: Path, checkpoint: dict, episode_count: int | None
) -> tuple[LanguageWindowDataset, list[EpisodeId]]:
    config = checkpoint["run_config"]
    split_path = dataset / "splits" / "split.json"
    split_hash = compute_file_sha256(split_path)
    normalizer = Normalizer.load(dataset / "splits" / "normalizer.json")
    if (
        checkpoint["split_file_sha256"] != split_hash
        or checkpoint["normalization_stats"] != normalizer.to_dict()
    ):
        raise ValueError("Training data does not match the starting checkpoint")
    split = load_split(split_path, dataset_dir=dataset)
    episode_ids = split["train"]
    if episode_count is not None:
        if not 1 <= episode_count <= len(episode_ids):
            raise ValueError(f"Expected 1 to {len(episode_ids)} training episodes")
        indices = np.random.default_rng(SUBSET_SEED).choice(
            len(episode_ids), episode_count, replace=False
        )
        episode_ids = [episode_ids[index] for index in sorted(indices)]
    sequence = config["sequence"]
    windows = WindowDataset.from_split(
        dataset,
        episode_ids,
        history_frames=sequence["history_frames"],
        prediction_steps=sequence["prediction_steps"],
        max_neighbors=config["data"]["neighbors"],
        normalizer=normalizer,
        include_ego_speed=True,
    )
    language = dataset / "language"
    tokenizer, annotations = load_language_artifacts(language, config, split_hash)
    if (
        tokenizer.to_dict() != checkpoint["tokenizer"]
        or annotations != config["language"]["annotations"]
    ):
        raise ValueError("The original train annotations do not match the checkpoint")

    with np.load(language / "train.npz", allow_pickle=False) as archive:
        included = np.isin(archive["episode_id"], [parse_episode_int_id(ep) for ep in episode_ids])
        selected = {
            field: archive[field][included] for field in ("episode_id", "t", "instruction", "text")
        }
    with TemporaryDirectory() as staging:
        annotations_path = Path(staging) / "subset.npz"
        np.savez_compressed(annotations_path, **selected)
        labeled = LanguageWindowDataset(
            windows,
            annotations_path,
            tokenizer,
            annotations,
            split="train",
            seed=config["seed"],
            instruction_dropout=config["language"]["instruction_dropout"],
        )
    return labeled, episode_ids


def run_arm(
    initial: Path,
    data: LanguageWindowDataset,
    episode_ids: list[EpisodeId],
    output: Path,
    target_multiplier: float,
) -> None:
    model, checkpoint = load_checkpoint(initial)
    config = checkpoint["run_config"]
    seed = config["seed"]
    set_seed(seed)
    counts = np.bincount(data.labels, minlength=len(INSTRUCTIONS))
    targets = [INSTRUCTIONS.index(label) for label in TARGETS]
    if (counts[targets] == 0).any():
        raise ValueError("The training subset needs examples of both target maneuvers")
    power = config["language"]["class_sampling_power"]
    weights = counts[data.labels].astype(float) ** -power
    weights[np.isin(data.labels, targets)] *= target_multiplier
    sampler = WeightedRandomSampler(
        weights,
        num_samples=SAMPLES_PER_EPOCH,
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )
    loader = DataLoader(data, batch_size=BATCH_SIZE, sampler=sampler)
    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=config["train"]["weight_decay"],
        betas=tuple(config["train"]["betas"]),
        eps=config["train"]["eps"],
    )
    output.mkdir(parents=True, exist_ok=False)
    settings = {
        "initial_checkpoint_sha256": compute_file_sha256(initial),
        "split_sha256": checkpoint["split_file_sha256"],
        "subset_seed": SUBSET_SEED,
        "train_episodes": episode_ids,
        "window_counts": {label.value: int(counts[i]) for i, label in enumerate(INSTRUCTIONS)},
        "training_seed": seed,
        "target_labels": [label.value for label in TARGETS],
        "target_multiplier": target_multiplier,
        "class_sampling_power": power,
        "learning_rate": LEARNING_RATE,
        "epochs": EPOCHS,
        "samples_per_epoch": SAMPLES_PER_EPOCH,
        "batch_size": BATCH_SIZE,
    }
    save_run_config(settings, output, repo_dir=REPO)
    losses = []
    for epoch in range(1, EPOCHS + 1):
        data.set_epoch(epoch)
        loss = _train_epoch(model, loader, optimizer)
        if not np.isfinite(loss):
            raise FloatingPointError(f"Nonfinite training loss at epoch {epoch}")
        losses.append(loss)
        print(f"{output.name} seed={seed} epoch={epoch} train_loss={loss:.6f}", flush=True)
    checkpoint.pop("best_epoch", None)
    checkpoint.pop("val_metrics", None)
    checkpoint.update(
        model_state_dict=model.state_dict(),
        initial_git=checkpoint["git"],
        git=git_provenance(REPO),
        maneuver_finetune=settings,
    )
    pending = output / "final.pt.partial"
    torch.save(checkpoint, pending)
    pending.rename(output / "final.pt")
    (output / "training.json").write_text(
        json.dumps({"epoch_losses": losses}, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--initial-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-episodes", type=int, default=128)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    model, checkpoint = load_checkpoint(args.initial_checkpoint)
    del model
    dataset, episodes = load_training_subset(args.dataset, checkpoint, args.train_episodes)
    print(f"Loaded {len(dataset)} labeled windows from {len(episodes)} train episodes", flush=True)
    run_arm(args.initial_checkpoint, dataset, episodes, args.output / "matched", 1.0)
    run_arm(args.initial_checkpoint, dataset, episodes, args.output / "targeted", EXTRA_WEIGHT)


if __name__ == "__main__":
    main()
