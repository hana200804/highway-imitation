"""Run reproducible closed-loop maneuver diagnostics on EXP-24 artifacts."""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from hwil.config import load_inherited_config
from hwil.dataset import Normalizer
from hwil.eval import load_eval_config
from hwil.language import Instruction
from hwil.maneuver_diagnostics import (
    capture_t6_pixel_history,
    probe_counterfactual_t6,
    summarize_episodes_csv,
    summarize_train_split_geometry,
    trace_language_episode,
)
from hwil.train import load_checkpoint


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _parse_trace_case(spec: str) -> tuple[int, int, str]:
    parts = spec.split(":")
    if len(parts) == 2:
        return int(parts[0]), int(parts[1]), "correct"
    if len(parts) == 3:
        return int(parts[0]), int(parts[1]), parts[2]
    raise argparse.ArgumentTypeError(
        f"Expected trace case 'train_seed:env_seed[:mode]', got {spec!r}"
    )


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
    parser.add_argument("--dataset-dir", type=Path, default=None)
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

    torch.set_num_threads(1)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    config = load_inherited_config(args.eval_config)
    config.update(load_eval_config(args.eval_config.parent / config["eval_config"]))

    # 1. Summarize existing baseline episodes.csv (and optional multi-seed CSV).
    baseline_summary = summarize_episodes_csv(args.episodes_csv)
    _write_csv(args.out_dir / "baseline_episodes_summary.csv", baseline_summary)
    multiseed_summary = (
        summarize_episodes_csv(args.multiseed_csv) if args.multiseed_csv is not None else []
    )
    if multiseed_summary:
        _write_csv(args.out_dir / "multiseed_episodes_summary.csv", multiseed_summary)

    # 2. Load required checkpoints once.
    needed_seeds = sorted(
        {seed for seed, _, _ in args.trace_cases} | set(args.probe_train_seeds)
    )
    loaded: dict[int, tuple[Any, dict[str, Any], Normalizer]] = {}
    for seed in needed_seeds:
        ckpt_path = args.runs_dir / f"seed{seed}" / "best.pt"
        model, ckpt = load_checkpoint(ckpt_path)
        normalizer = Normalizer.from_dict(ckpt["normalization_stats"])
        loaded[seed] = (model, ckpt, normalizer)

    # 3. Trace representative closed-loop episodes through evaluate_episode + InstructionRollout.
    trace_summaries: list[dict[str, Any]] = []
    for train_seed, env_seed, mode in args.trace_cases:
        model, ckpt, normalizer = loaded[train_seed]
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

    # 4. Counterfactual t=6 probes (instruction ablation + speed sweep).
    instr_probe_rows: list[dict[str, Any]] = []
    speed_sweep_rows: list[dict[str, Any]] = []
    speed_grid = (18.0, 20.0, 21.9, 23.0, 24.0, 25.0)
    for env_seed in args.probe_seeds:
        pix, v0, _ = capture_t6_pixel_history(config, env_seed)
        for train_seed in args.probe_train_seeds:
            model, ckpt, normalizer = loaded[train_seed]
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

    # 5. Optional exact train split geometry summary.
    train_geometry = (
        summarize_train_split_geometry(args.dataset_dir)
        if args.dataset_dir is not None
        else None
    )
    if train_geometry is not None:
        (args.out_dir / "train_geometry.json").write_text(
            json.dumps(train_geometry, indent=2) + "\n", encoding="utf-8"
        )

    payload = {
        "eval_config": str(args.eval_config),
        "runs_dir": str(args.runs_dir),
        "episodes_csv": str(args.episodes_csv),
        "multiseed_csv": str(args.multiseed_csv) if args.multiseed_csv else None,
        "dataset_dir": str(args.dataset_dir) if args.dataset_dir else None,
        "baseline_summary_rows": len(baseline_summary),
        "multiseed_summary_rows": len(multiseed_summary),
        "traced_episodes": trace_summaries,
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(f"Wrote diagnostics to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
