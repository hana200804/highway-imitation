"""Select or test a Pure Pursuit gain on separate sets of paired scenarios."""

import argparse
import csv
from math import comb
from pathlib import Path
from statistics import mean

from hwil.language import Instruction
from scripts.report_maneuver_ablation import match_cases

CANDIDATES = ("gain07", "gain09")
SEEDS = {"selection": range(200000, 200100), "test": range(100000, 100100)}
LANE_LABELS = (Instruction.LANE_LEFT, Instruction.LANE_RIGHT)
GROUPS = {
    "all": None,
    "lane_changes": LANE_LABELS,
    **{label.value: (label,) for label in LANE_LABELS},
}


def read_episodes(directory: Path, training_seed: int, seeds: range) -> dict[int, dict]:
    with (directory / "episodes.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    episodes = {int(row["seed"]): row for row in rows}
    if len(rows) != len(episodes) or episodes.keys() != set(seeds):
        raise ValueError(f"Expected exactly the reserved seeds in {directory}")
    if any(row["mode"] != "correct" or int(row["training_seed"]) != training_seed for row in rows):
        raise ValueError(f"Unexpected rollout mode or checkpoint seed in {directory}")
    return episodes


def summarize(episodes: list[dict], control: list[dict], arm: str, seed: int | str) -> list[dict]:
    rows = []
    for group, labels in GROUPS.items():
        pairs = [
            (a, b)
            for a, b in zip(control, episodes, strict=True)
            if labels is None or a["requested_instruction"] in labels
        ]
        if not pairs:
            continue
        selected = [b for _, b in pairs]
        accepted = [(a, b) for a, b in pairs if a["instruction_accepted"] == "True"]
        gains = sum(a["followed"] == "False" and b["followed"] == "True" for a, b in accepted)
        losses = sum(a["followed"] == "True" and b["followed"] == "False" for a, b in accepted)
        discordant = gains + losses
        tail = sum(comb(discordant, k) for k in range(min(gains, losses) + 1))
        p = min(1.0, 2 * tail / 2**discordant)
        rows.append(
            {
                "training_seed": seed,
                "arm": arm,
                "group": group,
                "episodes": len(selected),
                "accepted": len(accepted),
                "followed": sum(row["followed"] == "True" for row in selected),
                "collisions": sum(row["crashed"] == "True" for row in selected),
                "mean_distance_m": mean(float(row["distance_m"]) for row in selected),
                "fallback_steps": sum(int(row["fallback_count"]) for row in selected),
                "safety_checks": sum(int(row["safety_checks"]) for row in selected),
                "candidate_only": gains if arm != "default" else "",
                "default_only": losses if arm != "default" else "",
                "exact_mcnemar_p": p if arm != "default" and accepted else "",
            }
        )
    return rows


def aggregate(directory: Path, arms: tuple[str, ...], seeds: range) -> list[dict]:
    pooled = {arm: [] for arm in arms}
    output = []
    for seed in (0, 1, 2):
        runs = {arm: read_episodes(directory / arm / f"seed{seed}", seed, seeds) for arm in arms}
        control = [runs["default"][key] for key in seeds]
        for arm, episodes in runs.items():
            match_cases(runs["default"], episodes)
            selected = [episodes[key] for key in seeds]
            pooled[arm].extend(selected)
            output.extend(summarize(selected, control, arm, seed))
    for arm, episodes in pooled.items():
        output.extend(summarize(episodes, pooled["default"], arm, "pooled"))
    return [{"seed_start": seeds.start, **row} for row in output]


def select_gain(rows: list[dict]) -> str:
    pooled = {(row["arm"], row["group"]): row for row in rows if row["training_seed"] == "pooled"}
    # Prefer the smaller gain when completion and collision counts are tied.
    return max(
        CANDIDATES,
        key=lambda arm: (
            pooled[arm, "lane_changes"]["followed"],
            -pooled[arm, "all"]["collisions"],
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=SEEDS, required=True)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate", choices=CANDIDATES, help="Gain chosen on the selection set")
    args = parser.parse_args()
    selecting = args.stage == "selection"
    if selecting == bool(args.candidate):
        parser.error("Pass --candidate for the test stage only")
    arms = ("default", *CANDIDATES) if selecting else ("default", args.candidate)
    rows = aggregate(args.eval_dir, arms, SEEDS[args.stage])
    pending = args.output.with_suffix(".csv.partial")
    with pending.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(args.output)
    if selecting:
        print(select_gain(rows))


if __name__ == "__main__":
    main()
