"""Collect, split and label the supplemental SPEED_UP expert episodes."""

import argparse
import csv
from pathlib import Path

import numpy as np

from hwil.config import load_inherited_config, resolve_data_root
from hwil.data import collect_dataset, load_data_config
from hwil.dataset import EGO_SPEED_INDEX, build_splits_and_normalizer, load_episode_npz
from hwil.language import LabelThresholds
from hwil.speedup_data import speedup_anchors
from hwil.split import SPLIT_NAMES, episode_file, load_split

if __package__:
    from .label_instructions import label_dataset
else:
    from label_instructions import label_dataset

REPO = Path(__file__).resolve().parents[1]
LANGUAGE_CONFIG = REPO / "configs" / "language_pixels_speedup.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    language = load_inherited_config(LANGUAGE_CONFIG)
    config = load_data_config(LANGUAGE_CONFIG.parent / language["dataset_config"])
    root = resolve_data_root()
    dataset = root / "datasets" / config["data"]["version"]
    thresholds = LabelThresholds(**language["labelling"])
    sequence = config["sequence"]

    def anchors(arrays: dict[str, np.ndarray]) -> np.ndarray:
        return speedup_anchors(
            arrays,
            sequence["history_frames"],
            sequence["prediction_steps"],
            config["speedup"]["anchor_mps"],
            thresholds,
        )

    def rejection(arrays: dict[str, np.ndarray]) -> str | None:
        return None if anchors(arrays).size else "no_speedup_window_in_band"

    if not dataset.exists():
        collect_dataset(config, root, repo_dir=REPO, episode_filter=rejection)
    args.output.mkdir(parents=True, exist_ok=True)
    print(build_splits_and_normalizer(config, root), flush=True)
    print(label_dataset(LANGUAGE_CONFIG, root, args.output / "label_distribution.md"), flush=True)

    split = load_split(dataset / "splits" / "split.json")
    rows = []
    for name in SPLIT_NAMES:
        for episode_id in split[name]:
            episode = load_episode_npz(episode_file(dataset, episode_id), load_pixels=False)
            for anchor in anchors(episode):
                speed = episode["ego"][anchor, EGO_SPEED_INDEX]
                future_speed = episode["ego"][
                    anchor + sequence["prediction_steps"], EGO_SPEED_INDEX
                ]
                rows.append((name, episode_id, anchor, float(speed), float(future_speed - speed)))
    pending = args.output / "coverage.csv.partial"
    with pending.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("split", "episode_id", "t", "anchor_speed_mps", "speed_gain_mps"))
        writer.writerows(rows)
    pending.replace(args.output / "coverage.csv")


if __name__ == "__main__":
    main()
