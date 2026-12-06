"""Split dataset episodes into train/val/test and fit train-only normalization stats."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from hwil.config import resolve_data_root
from hwil.dataset import build_splits_and_normalizer, load_dataset_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="Path to dataset YAML config")
    args = parser.parse_args()

    started = perf_counter()
    config = load_dataset_config(args.config)
    summary = build_splits_and_normalizer(config, data_root=resolve_data_root())
    summary["wall_clock_seconds"] = perf_counter() - started
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
