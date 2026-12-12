"""Frozen SigLIP features and their dataset-bound caches."""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from hwil.config import Config, compute_file_sha256

file_sha256 = compute_file_sha256


def cache_path(config: Config, data_root: Path, modality: str) -> Path:
    """Return the version- and revision-scoped embedding cache path for ``modality``."""
    revision = config["pretrained"]["revision"]
    precision = config["pretrained"]["precision"]
    return (
        data_root
        / "embeddings"
        / config["data"]["version"]
        / revision
        / f"{modality}_{precision}.npz"
    )


def cache_source(config: Config, dataset_dir: Path, modality: str) -> Config:
    """Build the provenance descriptor that binds an embedding cache to its inputs."""
    source = {
        "model_id": config["pretrained"]["model_id"],
        "revision": config["pretrained"]["revision"],
        "data_version": config["data"]["version"],
        "split_sha256": file_sha256(dataset_dir / "splits" / "split.json"),
        "dimension": config["model"][f"{modality}_embedding_dim"],
        "precision": config["pretrained"]["precision"],
    }
    if modality == "text":
        if config["language"].get("canonicalize_instructions"):
            raise ValueError("Frozen text features require raw instructions")
        source["annotations_sha256"] = file_sha256(dataset_dir / "language" / "config.yaml")
    else:
        source["dataset_metadata_sha256"] = file_sha256(dataset_dir / "metadata.json")
    return source


def bind_embedding_caches(config: Config, data_root: Path) -> None:
    """Verify cache source and content, recording digests in the resolved run config."""
    provenance = {}
    for modality in ("vision", "text"):
        if not config.get("model", {}).get(f"{modality}_embedding_dim"):
            continue
        path = cache_path(config, data_root, modality)
        source = cache_source(config, data_root / "datasets" / config["data"]["version"], modality)
        with np.load(path, allow_pickle=False) as archive:
            if json.loads(str(archive["source"])) != source:
                raise ValueError(f"Embedding cache does not match the run configuration: {path}")
        provenance[modality] = {**source, "embedding_sha256": file_sha256(path)}
    expected = config.get("embedding_provenance")
    if expected is not None and provenance != expected:
        raise ValueError("Embedding caches differ from the checkpoint")
    if provenance:
        config["embedding_provenance"] = provenance


def load_text_features(config: Config, root: Path) -> dict[str, Tensor] | None:
    """Load and validate cached phrase-to-embedding vectors when frozen text is enabled."""
    if not config.get("model", {}).get("text_embedding_dim"):
        return None
    with np.load(cache_path(config, root, "text"), allow_pickle=False) as archive:
        phrases = archive["phrases"].tolist()
        features = archive["features"]
    width = config["model"]["text_embedding_dim"]
    if (
        features.shape != (len(phrases), width)
        or len(set(phrases)) != len(phrases)
        or "" not in phrases
        or features.dtype != np.float32
        or not np.isfinite(features).all()
    ):
        raise ValueError("Invalid text embedding cache")
    return dict(zip(phrases, torch.from_numpy(features), strict=True))


class FrozenSiglip:
    """Use pinned processor and model weights with gradients disabled."""

    def __init__(self, settings: Config, device: str) -> None:
        from transformers import AutoModel, AutoProcessor

        model_id, revision = settings["model_id"], settings["revision"]
        self.device = torch.device(device)
        self.dtype = {"float16": torch.float16, "float32": torch.float32}[settings["precision"]]
        self.model = (
            AutoModel.from_pretrained(model_id, revision=revision, use_safetensors=True)
            .to(self.device, self.dtype)
            .eval()
            .requires_grad_(False)
        )
        self.processor = AutoProcessor.from_pretrained(model_id, revision=revision)

    @torch.inference_mode()
    def text(self, phrases: Sequence[str]) -> Tensor:
        inputs = self.processor(
            text=list(phrases), padding="max_length", truncation=True, return_tensors="pt"
        ).to(self.device)
        return self.model.get_text_features(**inputs).float().cpu()

    @torch.inference_mode()
    def vision(self, frames: np.ndarray) -> Tensor:
        if frames.dtype != np.uint8 or frames.ndim != 3:
            raise ValueError("Expected grayscale uint8 frames shaped (T, W, H)")
        images = np.repeat(frames.transpose(0, 2, 1)[..., None], 3, axis=-1)
        inputs = self.processor(images=list(images), return_tensors="pt").to(
            self.device, self.dtype
        )
        return self.model.get_image_features(**inputs).float().cpu()
