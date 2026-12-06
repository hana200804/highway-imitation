"""Export a checkpoint as a versioned CPU inference package."""

import argparse
from pathlib import Path

from hwil.export import DEFAULT_CONTROLLER_CONFIG, export_release


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to the checkpoint")
    parser.add_argument("--out", type=Path, required=True, help="New or empty release directory")
    parser.add_argument(
        "--controller-config",
        type=Path,
        default=DEFAULT_CONTROLLER_CONFIG,
        help="Controller and safety YAML to package (default: configs/controller.yaml)",
    )
    parser.add_argument(
        "--quantize", action="store_true", help="Export dynamic qint8 linear layers"
    )
    args = parser.parse_args()
    print(
        export_release(
            args.checkpoint,
            args.out,
            quantize=args.quantize,
            controller_config=args.controller_config,
        )
    )


if __name__ == "__main__":
    main()
