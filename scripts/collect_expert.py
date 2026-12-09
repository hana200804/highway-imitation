"""Collect a versioned dataset of IDM/MOBIL expert rollouts."""

import argparse
import json
from pathlib import Path

from hwil.config import resolve_data_root
from hwil.data import collect_dataset, load_data_config

REPO_DIR = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", required=True, type=Path, help="Collection YAML for kinematics or pixels"
    )
    args = parser.parse_args()

    config = load_data_config(args.config)
    dataset_dir = collect_dataset(config, resolve_data_root(), repo_dir=REPO_DIR)
    metadata = json.loads((dataset_dir / "metadata.json").read_text(encoding="utf-8"))
    summary = {key: metadata[key] for key in ("version", "counts", "stats", "wall_clock_seconds")}
    print(json.dumps({"dataset_dir": str(dataset_dir), **summary}, indent=2))


if __name__ == "__main__":
    main()
