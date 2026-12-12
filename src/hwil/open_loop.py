"""Evaluate checkpoint policies and a constant-velocity baseline on held-out windows."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from hwil.config import Config
from hwil.dataset import Normalizer, WindowDataset, compute_file_sha256, load_dataset_metadata
from hwil.language import WordTokenizer
from hwil.language_dataset import LanguageWindowDataset, load_language_artifacts
from hwil.language_open_loop import score_language_split
from hwil.pixels import PIXEL_POLICY_TYPES, PIXEL_SPEED_POLICY
from hwil.pretrained import bind_embedding_caches, cache_path, load_text_features
from hwil.split import EpisodeId, EpisodeSplit, load_split, parse_episode_int_id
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


def _checkpoint_split(
    config: Config, data_root: Path, normalizer: Normalizer | None
) -> tuple[Path, EpisodeSplit, str]:
    version = config["data"]["version"]
    dataset_dir = data_root / "datasets" / version
    split_path = dataset_dir / "splits" / "split.json"
    split_hash = compute_file_sha256(split_path)
    if normalizer is not None and (
        normalizer.data_version != version or normalizer.split_file_sha256 != split_hash
    ):
        raise ValueError("Checkpoint normalizer does not match the selected dataset and split.json")
    return dataset_dir, load_split(split_path, dataset_dir=dataset_dir), split_hash


def _held_out_dataset(
    config: Config,
    dataset_dir: Path,
    episodes: Sequence[EpisodeId],
    normalizer: Normalizer | None,
    vision_cache: Path | None = None,
) -> WindowDataset:
    sequence = config["sequence"]
    model_type = config.get("model", {}).get("type")
    return WindowDataset.from_split(
        dataset_dir,
        episodes,
        history_frames=sequence["history_frames"],
        prediction_steps=sequence["prediction_steps"],
        max_neighbors=config["data"]["neighbors"],
        normalizer=normalizer,
        load_pixels=model_type in PIXEL_POLICY_TYPES,
        include_ego_speed=model_type == PIXEL_SPEED_POLICY,
        vision_cache=vision_cache,
    )


def held_out_loaders(
    config: Config,
    data_root: Path,
    normalizer: Normalizer | None,
    *,
    tokenizer: WordTokenizer | None = None,
) -> tuple[dict[str, DataLoader], str]:
    """Build validation and test DataLoaders verified against split and cache provenance."""
    dataset_dir, split, split_hash = _checkpoint_split(config, data_root, normalizer)
    bind_embedding_caches(config, data_root)
    features = load_text_features(config, data_root)
    vision_cache = (
        cache_path(config, data_root, "vision")
        if config.get("model", {}).get("vision_embedding_dim")
        else None
    )
    if tokenizer is not None:
        language_dir = dataset_dir / "language"
        saved_tokenizer, language_config = load_language_artifacts(language_dir, config, split_hash)
        if (
            saved_tokenizer.to_dict() != tokenizer.to_dict()
            or language_config != config["language"]["annotations"]
        ):
            raise ValueError("Checkpoint language settings do not match the selected annotations")
    loaders = {}
    for name in EVAL_SPLITS:
        dataset = _held_out_dataset(config, dataset_dir, split[name], normalizer, vision_cache)
        if tokenizer is not None:
            dataset = LanguageWindowDataset(
                dataset,
                language_dir / f"{name}.npz",
                tokenizer,
                language_config,
                split=name,
                seed=config["seed"],
                text_features=features,
            )
        loaders[name] = DataLoader(dataset, batch_size=config["dataset"]["batch_size"])
    return loaders, split_hash


def _score_reference_test(
    model: nn.Module, config: Config, data_root: Path, normalizer: Normalizer, version: str
) -> Config:
    if config["model"]["type"] not in PIXEL_POLICY_TYPES:
        raise ValueError("Reference test scoring requires a pixel checkpoint")
    if config["model"].get("vision_embedding_dim"):
        raise ValueError("Frozen vision evaluation requires a cache for the selected dataset")
    if Path(version).parts != (version,) or version == "..":
        raise ValueError("The test data version must be a single directory name")

    _, training_split, _ = _checkpoint_split(config, data_root, normalizer)
    reference_dir = data_root / "datasets" / version
    reference_config = load_dataset_metadata(reference_dir).get("config", {})
    observation = reference_config.get("env", {}).get("config", {}).get("observation")
    if observation != config["env"]["config"]["observation"]:
        raise ValueError("Reference test observation settings do not match the pixel checkpoint")
    if reference_config.get("sequence", {}).get("dt") != config["sequence"]["dt"]:
        raise ValueError("Reference test sequence.dt does not match the pixel checkpoint")

    reference_path = reference_dir / "splits" / "split.json"
    reference_test = load_split(reference_path, dataset_dir=reference_dir)["test"]
    held_out_ids = {parse_episode_int_id(episode) for episode in training_split["test"]}
    if not reference_test or not all(
        parse_episode_int_id(episode) in held_out_ids for episode in reference_test
    ):
        raise ValueError("Reference test episodes must all be in the checkpoint's test split")
    reference_sha256 = compute_file_sha256(reference_path)
    if version == training_split.preserve_splits_from and (
        reference_sha256 != training_split.reference_split_sha256
    ):
        raise ValueError("Reference test split SHA-256 does not match preserved split provenance")

    dataset = _held_out_dataset(config, reference_dir, reference_test, normalizer)
    loader = DataLoader(dataset, batch_size=config["dataset"]["batch_size"])
    scores = evaluate_policy(model, loader, normalizer)
    return {
        "test_data_version": version,
        "test_split_file_sha256": reference_sha256,
        **{f"test_{key}": scores[key] for key in ("ade_m", "fde_m")},
    }


def score_checkpoint(
    path: str | Path, data_root: Path, *, test_data_version: str | None = None
) -> Config:
    """Score the checkpoint's held-out splits or a verified test subset from another version."""
    model, checkpoint = load_checkpoint(path)
    config = checkpoint["run_config"]
    torch.set_num_threads(config["train"]["num_threads"])
    normalizer = Normalizer.from_dict(checkpoint["normalization_stats"])
    if (normalizer.data_version, normalizer.split_file_sha256) != (
        checkpoint["data_version"],
        checkpoint["split_file_sha256"],
    ):
        raise ValueError("Checkpoint data provenance does not match its saved normalizer")
    if test_data_version is not None:
        return _score_reference_test(model, config, data_root, normalizer, test_data_version)
    tokenizer = (
        WordTokenizer.from_dict(checkpoint["tokenizer"]) if "tokenizer" in checkpoint else None
    )
    loaders, _ = held_out_loaders(config, data_root, normalizer, tokenizer=tokenizer)
    if tokenizer is None:
        return score_splits(model, loaders, normalizer)
    per_class = {
        split: score_language_split(model, loader, normalizer, split=split, mode="correct", seed=0)
        for split, loader in loaders.items()
    }
    return {
        **{
            f"{split}_{key}": scores["all"][key]
            for split, scores in per_class.items()
            for key in ("ade_m", "fde_m")
        },
        "per_class": per_class,
    }


def score_constant_velocity(config: Config, data_root: Path) -> tuple[dict[str, float], str]:
    """Evaluate constant velocity directly on the unnormalized held-out windows."""
    loaders, split_hash = held_out_loaders(config, data_root, None)
    sequence = config["sequence"]
    model = ConstantVelocityPolicy(sequence["prediction_steps"], sequence["dt"])
    return score_splits(model, loaders, None), split_hash
