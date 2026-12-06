"""Export a checkpoint as a versioned CPU inference package."""

import argparse
from pathlib import Path

from hwil.export import export_release


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to the checkpoint")
    parser.add_argument("--out", type=Path, required=True, help="Output release directory")
    parser.add_argument(
        "--quantize", action="store_true", help="Export dynamic qint8 linear layers"
    )
    args = parser.parse_args()
    print(export_release(args.checkpoint, args.out, quantize=args.quantize))


if __name__ == "__main__":
    main()
