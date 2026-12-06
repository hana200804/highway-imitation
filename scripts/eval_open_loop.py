"""Evaluate a waypoint checkpoint on its validation and test splits."""

import argparse
import json
from pathlib import Path

from hwil.config import resolve_data_root
from hwil.open_loop import score_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path, help="Path to best.pt")
    args = parser.parse_args()
    print(
        json.dumps(
            score_checkpoint(args.checkpoint, resolve_data_root()), indent=2, allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
