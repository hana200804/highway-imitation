"""Aggregate paired closed-loop runs by training seed and by requested instruction."""

import argparse
import csv
from pathlib import Path
from statistics import mean

from hwil.eval_report import exact_mcnemar, match_cases
from hwil.language import Instruction


def read_cases(directory: Path, training_seed: int, env_seeds: range) -> dict[int, dict]:
    """Load and validate paired ``episodes.csv`` rows keyed by environment seed."""
    with (directory / "episodes.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    cases = {int(row["seed"]): row for row in rows}
    if cases.keys() != set(env_seeds) or len(rows) != len(cases):
        raise ValueError(f"Missing, unexpected or duplicate environment seeds in {directory}")
    if any(
        int(row["training_seed"]) != training_seed
        or row["mode"] != "correct"
        or (row["requested_instruction"] and row["requested_instruction"] not in Instruction)
        for row in rows
    ):
        raise ValueError(f"Unexpected training seed, mode or requested instruction in {directory}")
    return cases


def paired_summary(control: list[dict], candidate: list[dict], arms: tuple[str, str]) -> list[dict]:
    """Compare paired control and candidate rollouts per instruction group with exact McNemar."""
    outcomes = []
    groups = {
        "all": None,
        "lane_changes": {Instruction.LANE_LEFT, Instruction.LANE_RIGHT},
        **{label.value: {label} for label in Instruction},
    }
    for group, labels in groups.items():
        pairs = [
            (a, b)
            for a, b in zip(control, candidate, strict=True)
            if labels is None or a["requested_instruction"] in labels
        ]
        if not pairs:
            continue
        win = loss = 0
        for a, b in pairs:
            if a["instruction_accepted"] == "True":
                win += a["followed"] == "False" and b["followed"] == "True"
                loss += a["followed"] == "True" and b["followed"] == "False"
        accepted = sum(a["instruction_accepted"] == "True" for a, _ in pairs)
        for index, arm in enumerate(arms):
            episodes = [pair[index] for pair in pairs]
            outcomes.append(
                {
                    "arm": arm,
                    "group": group,
                    "episodes": len(episodes),
                    "accepted": accepted,
                    "followed": sum(row["followed"] == "True" for row in episodes),
                    "collisions": sum(row["crashed"] == "True" for row in episodes),
                    "mean_distance_m": mean(float(row["distance_m"]) for row in episodes),
                    "fallback_steps": sum(int(row["fallback_count"]) for row in episodes),
                    "safety_checks": sum(int(row["safety_checks"]) for row in episodes),
                    "candidate_only": win if index == 1 else "",
                    "control_only": loss if index == 1 else "",
                    "exact_mcnemar_p": exact_mcnemar(win, loss) if index == 1 and accepted else "",
                }
            )
    return outcomes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--control", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--seed-start", type=int, default=100000)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--training-seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    arms = (args.control, args.candidate)
    if len(set(args.training_seeds)) != len(args.training_seeds) or arms[0] == arms[1]:
        parser.error("Use distinct training seeds and arms")
    env_seeds = range(args.seed_start, args.seed_start + args.episodes)
    pooled_a, pooled_b, output = [], [], []
    for seed in args.training_seeds:
        control, candidate = [
            read_cases(args.eval_dir / arm / f"seed{seed}", seed, env_seeds) for arm in arms
        ]
        match_cases(control, candidate)
        a = [control[key] for key in env_seeds]
        b = [candidate[key] for key in env_seeds]
        pooled_a.extend(a)
        pooled_b.extend(b)
        output.extend({"training_seed": seed, **row} for row in paired_summary(a, b, arms))
    pooled = paired_summary(pooled_a, pooled_b, arms)
    output.extend({"training_seed": "pooled", **row} for row in pooled)
    pending = args.output.with_suffix(".csv.partial")
    with pending.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(output[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)
    pending.replace(args.output)


if __name__ == "__main__":
    main()
