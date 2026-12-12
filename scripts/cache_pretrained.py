"""Cache frozen features once for one modality and the configured dataset split."""

import argparse
import json
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZIP_STORED, ZipFile

import numpy as np

from hwil.config import compute_file_sha256, load_config, resolve_data_root
from hwil.dataset import load_episode_npz
from hwil.pretrained import FrozenSiglip, cache_path, cache_source
from hwil.split import SPLIT_NAMES, episode_file, load_split, parse_episode_int_id
from hwil.train import load_training_config


def text_cache(encoder: FrozenSiglip, dataset_dir: Path, source: dict, output: Path) -> None:
    """Encode all unique train and held-out instruction phrases into a single NPZ cache."""
    annotation = load_config(dataset_dir / "language" / "config.yaml")["config"]
    pools = annotation["paraphrases"]
    phrases = sorted(
        {""} | {text for pool in pools.values() for texts in pool.values() for text in texts}
    )
    features = encoder.text(phrases).numpy()
    if features.shape != (len(phrases), source["dimension"]) or not np.isfinite(features).all():
        raise ValueError("Unexpected text encoder output")
    np.savez(output, source=json.dumps(source), phrases=phrases, features=features)


def vision_cache(
    encoder: FrozenSiglip, dataset_dir: Path, source: dict, output: Path, batch_size: int
) -> None:
    """Encode every split episode's grayscale frames into an uncompressed per-episode archive."""
    split = load_split(dataset_dir / "splits" / "split.json", dataset_dir=dataset_dir)
    episodes = list(chain.from_iterable(split[name] for name in SPLIT_NAMES))
    with ZipFile(output, "w", compression=ZIP_STORED) as archive:
        with archive.open("source.npy", "w", force_zip64=True) as entry:
            np.save(entry, json.dumps(source), allow_pickle=False)
        for index, episode in enumerate(episodes, start=1):
            frames = load_episode_npz(episode_file(dataset_dir, episode))["pixels"]
            features = np.concatenate(
                [
                    encoder.vision(frames[i : i + batch_size]).numpy()
                    for i in range(0, len(frames), batch_size)
                ]
            )
            expected = (len(frames), source["dimension"])
            if features.shape != expected or not np.isfinite(features).all():
                raise ValueError(f"Unexpected vision encoder output for {episode}")
            name = f"{parse_episode_int_id(episode)}.npy"
            with archive.open(name, "w", force_zip64=True) as entry:
                np.save(entry, features, allow_pickle=False)
            if index % 25 == 0:
                print(f"Embedded {index}/{len(episodes)} episodes", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--modality", required=True, choices=("vision", "text"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    config = load_training_config(args.config)
    root = resolve_data_root()
    dataset_dir = root / "datasets" / config["data"]["version"]
    path = cache_path(config, root, args.modality)
    source = cache_source(config, dataset_dir, args.modality)
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            if json.loads(str(archive["source"])) != source:
                raise ValueError(f"An incompatible cache already exists: {path}")
        print(json.dumps({**source, "embedding_sha256": compute_file_sha256(path), "reused": True}))
        return
    started = perf_counter()
    encoder = FrozenSiglip(config["pretrained"], args.device)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as scratch:
        output = Path(scratch) / path.name
        if args.modality == "text":
            text_cache(encoder, dataset_dir, source, output)
        else:
            vision_cache(encoder, dataset_dir, source, output, config["pretrained"]["batch_size"])
        output.replace(path)
    print(
        json.dumps(
            {
                **source,
                "embedding_sha256": compute_file_sha256(path),
                "wall_seconds": perf_counter() - started,
                "reused": False,
            }
        )
    )


if __name__ == "__main__":
    main()
