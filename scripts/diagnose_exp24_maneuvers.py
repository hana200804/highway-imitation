"""Run reproducible closed-loop maneuver diagnostics on EXP-24 artifacts."""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter
from typing import Any

import pygame
import torch

from hwil.config import Config, git_provenance, load_inherited_config
from hwil.dataset import Normalizer, compute_file_sha256
from hwil.eval import load_eval_config
from hwil.language import ABLATIONS, Instruction
from hwil.maneuver_diagnostics import (
    capture_t6_pixel_history,
    probe_counterfactual_t6,
    summarize_episodes_csv,
    summarize_train_split_geometry,
    trace_language_episode,
)
from hwil.models import WaypointPolicy
from hwil.train import load_checkpoint

REPO = Path(__file__).resolve().parents[1]


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _parse_trace_case(spec: str) -> tuple[int, int, str]:
    parts = spec.split(":")
    if len(parts) not in (2, 3):
        raise argparse.ArgumentTypeError(
            f"Expected trace case 'train_seed:env_seed[:mode]', got {spec!r}"
        )
    mode = parts[2] if len(parts) == 3 else "correct"
    if mode not in ABLATIONS:
        raise argparse.ArgumentTypeError(
            f"Invalid trace mode {mode!r}, expected one of {ABLATIONS}"
        )
    return int(parts[0]), int(parts[1]), mode


def _load_compatible_checkpoint(
    path: Path, config: Config, split_hash: str, *, language: bool
) -> tuple[WaypointPolicy, Config, Normalizer]:
    model, checkpoint = load_checkpoint(path)
    normalizer = Normalizer.from_dict(checkpoint["normalization_stats"])
    if (
        checkpoint.get("split_file_sha256") != split_hash
        or normalizer.split_file_sha256 != split_hash
    ):
        raise ValueError(f"Checkpoint split SHA-256 does not match --dataset-dir: {path}")
    expected = config["traffic_envs"]["normal"]["config"]["observation"]
    observation = checkpoint["run_config"]["env"]["config"].get("observation", {})
    if (
        tuple(observation.get("observation_shape", ())) != tuple(expected["observation_shape"])
        or observation.get("stack_size") != expected["stack_size"]
    ):
        raise ValueError(f"Checkpoint observation shape does not match --eval-config: {path}")
    if bool(checkpoint["model_config"]["model"].get("language")) != language:
        raise ValueError(f"Expected a checkpoint with language={language}: {path}")
    return model, checkpoint, normalizer


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-config", type=Path, required=True)
    parser.add_argument(
        "--runs-dir",
        type=Path,
        required=True,
        help="Directory containing seed0/best.pt, seed1/best.pt, seed2/best.pt",
    )
    parser.add_argument("--episodes-csv", type=Path, required=True)
    parser.add_argument("--multiseed-csv", type=Path, default=None)
    parser.add_argument(
        "--dataset-dir", type=Path, help="Dataset for split validation and train geometry"
    )
    parser.add_argument(
        "--no-language-runs-dir",
        type=Path,
        help="Directory containing no-language seed checkpoints for no_language traces",
    )
    parser.add_argument(
        "--trace-cases",
        nargs="*",
        type=_parse_trace_case,
        default=[
            (0, 100002, "correct"),
            (0, 100007, "correct"),
            (0, 100062, "correct"),
            (0, 100003, "correct"),
            (0, 100001, "correct"),
            (0, 100004, "correct"),
            (1, 100003, "correct"),
            (2, 100003, "correct"),
            (2, 100002, "correct"),
        ],
    )
    parser.add_argument("--probe-seeds", nargs="*", type=int, default=[100002, 100003])
    parser.add_argument("--probe-train-seeds", nargs="*", type=int, default=[0, 1, 2])
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    started = perf_counter()
    git = git_provenance(REPO)
    config = load_inherited_config(args.eval_config)
    config.update(load_eval_config(args.eval_config.parent / config["eval_config"]))
    torch.set_num_threads(config["num_threads"])

    probe_seeds = args.probe_seeds if args.probe_train_seeds else []
    probe_train_seeds = set(args.probe_train_seeds) if probe_seeds else set()
    language_seeds = sorted({seed for seed, _, _ in args.trace_cases} | probe_train_seeds)
    no_language_seeds = sorted(
        {seed for seed, _, mode in args.trace_cases if mode == "no_language"}
    )
    if language_seeds and args.dataset_dir is None:
        parser.error("--dataset-dir is required for traces or counterfactual probes")
    if no_language_seeds and args.no_language_runs_dir is None:
        parser.error("--no-language-runs-dir is required for no_language traces")
    split_hash = (
        compute_file_sha256(args.dataset_dir / "splits" / "split.json")
        if args.dataset_dir is not None
        else None
    )
    paths = {
        ("language", seed): args.runs_dir / f"seed{seed}" / "best.pt" for seed in language_seeds
    }
    if args.no_language_runs_dir is not None:
        paths.update(
            {
                ("no_language", seed): args.no_language_runs_dir / f"seed{seed}" / "best.pt"
                for seed in no_language_seeds
            }
        )
    loaded = {}
    checkpoint_hashes: dict[str, dict[int, str]] = {}
    if split_hash is not None:
        for (role, seed), path in paths.items():
            loaded[role, seed] = _load_compatible_checkpoint(
                path, config, split_hash, language=role == "language"
            )
            checkpoint_hashes.setdefault(role, {})[seed] = compute_file_sha256(path)
    display_driver = None
    if loaded:
        pygame.display.init()
        display_driver = pygame.display.get_driver()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    baseline_summary = summarize_episodes_csv(args.episodes_csv)
    _write_csv(args.out_dir / "baseline_episodes_summary.csv", baseline_summary)
    multiseed_summary = (
        summarize_episodes_csv(args.multiseed_csv) if args.multiseed_csv is not None else []
    )
    if multiseed_summary:
        _write_csv(args.out_dir / "multiseed_episodes_summary.csv", multiseed_summary)

    trace_summaries: list[dict[str, Any]] = []
    for train_seed, env_seed, mode in args.trace_cases:
        model, ckpt, normalizer = loaded["language", train_seed]
        if mode == "no_language":
            model, _, normalizer = loaded["no_language", train_seed]
        diag = trace_language_episode(
            config,
            ckpt,
            model,
            normalizer,
            training_seed=train_seed,
            env_seed=env_seed,
            mode=mode,
        )
        trace_path = args.out_dir / f"trace_s{train_seed}_ep{env_seed}_{mode}.csv"
        _write_csv(trace_path, diag.steps)
        trace_summaries.append(
            {
                "training_seed": train_seed,
                "env_seed": env_seed,
                "mode": mode,
                "trace_csv": trace_path.name,
                "validator": diag.validator_summary,
                "episode": {
                    k: v
                    for k, v in diag.episode_metrics.items()
                    if k not in ("mean_inference_ms", "mean_obs_age_ms")
                },
            }
        )

    instr_probe_rows: list[dict[str, Any]] = []
    speed_sweep_rows: list[dict[str, Any]] = []
    speed_grid = (18.0, 20.0, 21.9, 23.0, 24.0, 25.0)
    for env_seed in probe_seeds:
        pix, v0, _ = capture_t6_pixel_history(config, env_seed)
        for train_seed in args.probe_train_seeds:
            model, ckpt, normalizer = loaded["language", train_seed]
            instr_probe_rows.extend(
                probe_counterfactual_t6(
                    config,
                    ckpt,
                    model,
                    normalizer,
                    pix,
                    training_seed=train_seed,
                    env_seed=env_seed,
                    ego_speeds=(v0,),
                )
            )
            speed_sweep_rows.extend(
                probe_counterfactual_t6(
                    config,
                    ckpt,
                    model,
                    normalizer,
                    pix,
                    training_seed=train_seed,
                    env_seed=env_seed,
                    ego_speeds=speed_grid,
                    instructions=(
                        Instruction.SPEED_UP,
                        Instruction.KEEP_LANE,
                        Instruction.SLOW_DOWN,
                    ),
                )
            )
    _write_csv(args.out_dir / "counterfactual_instructions.csv", instr_probe_rows)
    _write_csv(args.out_dir / "counterfactual_speed_sweep.csv", speed_sweep_rows)

    train_geometry = (
        summarize_train_split_geometry(args.dataset_dir) if args.dataset_dir is not None else None
    )
    if train_geometry is not None:
        (args.out_dir / "train_geometry.json").write_text(
            json.dumps(train_geometry, indent=2) + "\n", encoding="utf-8"
        )

    payload = {
        "eval_config": str(args.eval_config),
        "config": config,
        "git": git,
        "runs_dir": str(args.runs_dir),
        "no_language_runs_dir": str(args.no_language_runs_dir)
        if args.no_language_runs_dir
        else None,
        "episodes_csv": str(args.episodes_csv),
        "multiseed_csv": str(args.multiseed_csv) if args.multiseed_csv else None,
        "dataset_dir": str(args.dataset_dir) if args.dataset_dir else None,
        "split_sha256": split_hash,
        "checkpoint_sha256": checkpoint_hashes,
        "display_driver": display_driver,
        "baseline_summary_rows": len(baseline_summary),
        "multiseed_summary_rows": len(multiseed_summary),
        "traced_episodes": trace_summaries,
        "probe_seeds": probe_seeds,
        "probe_train_seeds": args.probe_train_seeds if probe_seeds else [],
        "wall_clock_seconds": perf_counter() - started,
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(f"Wrote diagnostics to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
