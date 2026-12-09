"""Evaluate a waypoint checkpoint on its validation and test splits."""

import argparse
import json
from pathlib import Path

from hwil.config import resolve_data_root
from hwil.open_loop import score_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path, help="Path to best.pt")
    parser.add_argument(
        "--test-data-version", help="Score a pixel checkpoint on another version's test subset"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            score_checkpoint(
                args.checkpoint, resolve_data_root(), test_data_version=args.test_data_version
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
