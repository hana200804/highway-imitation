"""Replay one arm of an EXP-24 follow-up on held-out scenarios."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import pygame
import torch

from hwil.config import load_config, load_inherited_config, save_run_config
from hwil.dataset import Normalizer, compute_file_sha256, load_dataset_metadata
from hwil.eval import held_out_seeds, load_eval_config

if __package__:
    from .eval_language import closed_loop_rows, write_rows
else:
    from eval_language import closed_loop_rows, write_rows

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs" / "eval_language_pixels_v2.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--no-language-checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, help="Training seed of both checkpoints")
    parser.add_argument("--seed-start", type=int, help="First seed of a reserved scenario range")
    parser.add_argument("--lookahead-config", type=Path, help="Override the Pure Pursuit gain")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")

    started = perf_counter()
    config = load_inherited_config(CONFIG)
    config.update(load_eval_config(CONFIG.parent / config["eval_config"]))
    config["closed_loop"]["checkpoint_seed"] = args.seed
    if args.seed_start is not None:
        config["evaluation"]["seed_start"] = args.seed_start
    if args.lookahead_config is not None:
        override = load_config(args.lookahead_config)
        controller = override.get("controller")
        if (
            override.keys() != {"controller"}
            or not isinstance(controller, dict)
            or controller.keys() != {"lookahead_gain_s"}
        ):
            parser.error("A lookahead config must contain only controller.lookahead_gain_s")
        config["controller"].update(controller)
    torch.set_num_threads(config["num_threads"])
    pygame.display.init()

    splits = args.dataset / "splits"
    normalizer = Normalizer.load(splits / "normalizer.json")
    split_hash = compute_file_sha256(splits / "split.json")
    if (normalizer.data_version, normalizer.split_file_sha256) != (
        config["data"]["version"],
        split_hash,
    ):
        raise ValueError("Normalizer provenance does not match the Phase 10 split")
    metadata = load_dataset_metadata(args.dataset)
    env_seeds = held_out_seeds(
        config["evaluation"]["seed_start"],
        config["evaluation"]["episodes"],
        (row["seed"] for row in metadata["episodes"]),
    )
    pair = {"language": args.checkpoint, "baseline": args.no_language_checkpoint}
    args.output.mkdir(parents=True, exist_ok=False)
    snapshot = save_run_config(
        {
            **config,
            "mode": "correct",
            "traffic": "normal",
            "display_driver": pygame.display.get_driver(),
            "split_sha256": split_hash,
            "checkpoint_sha256": {role: compute_file_sha256(path) for role, path in pair.items()},
        },
        args.output,
        repo_dir=REPO,
    )
    pending = args.output / "episodes.csv.partial"
    rows = closed_loop_rows({args.seed: pair}, config, normalizer, env_seeds, modes=("correct",))
    if write_rows(pending, rows) != len(env_seeds):
        raise ValueError("Incomplete held-out evaluation")
    metrics = {
        "git": load_config(snapshot)["git"],
        "wall_clock_seconds": perf_counter() - started,
    }
    (args.output / "evaluation.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    pending.rename(args.output / "episodes.csv")
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
