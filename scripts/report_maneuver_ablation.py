"""Summarize paired Phase 12 rollouts with the same cases in all three arms."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from hwil.config import git_provenance
from hwil.language import Instruction

REPO = Path(__file__).resolve().parents[1]
ARMS = ("baseline", "matched", "targeted")


def read_episodes(directory: Path, seed: int) -> dict[int, dict[str, str]]:
    with (directory / "episodes.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    episodes = {int(row["seed"]): row for row in rows}
    if set(episodes) != set(range(100000, 100100)) or len(episodes) != len(rows):
        raise ValueError(f"Expected all 100 original held-out environments in {directory}")
    if any(row["mode"] != "correct" or int(row["training_seed"]) != seed for row in rows):
        raise ValueError(f"Expected correct-instruction episodes for training seed {seed}")
    return episodes


def match_cases(reference: dict[int, dict], candidate: dict[int, dict]) -> None:
    if reference.keys() != candidate.keys():
        raise ValueError("Compared arms must use the same environment seeds")
    fields = ("training_seed", "instruction_text", "requested_instruction", "instruction_accepted")
    for seed, row in reference.items():
        if any(row[field] != candidate[seed][field] for field in fields):
            raise ValueError(f"Compared arms use different requests on environment seed {seed}")


def summarize(episodes: list[dict], matched: list[dict]) -> dict:
    accepted = sum(row["instruction_accepted"] == "True" for row in episodes)
    followed = sum(row["followed"] == "True" for row in episodes)
    crashes = sum(row["crashed"] == "True" for row in episodes)
    checks = sum(int(row["safety_checks"]) for row in episodes)
    fallback_steps = sum(int(row["fallback_count"]) for row in episodes)
    changes = [
        int(row["followed"] == "True") - int(control["followed"] == "True")
        for row, control in zip(episodes, matched, strict=True)
    ]
    return {
        "episodes": len(episodes),
        "accepted": accepted,
        "followed": followed,
        "collisions": crashes,
        "mean_distance_m": round(mean(float(row["distance_m"]) for row in episodes), 3),
        "fallback_steps": fallback_steps,
        "safety_checks": checks,
        "wins_vs_matched": changes.count(1),
        "losses_vs_matched": changes.count(-1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = perf_counter()
    git = git_provenance(REPO)
    metadata_path = args.output.with_name(f"{args.output.name}.meta.json")
    if metadata_path.exists():
        raise FileExistsError(metadata_path)
    results = []
    for seed in range(3):
        arms = {arm: read_episodes(args.eval_dir / arm / f"seed{seed}", seed) for arm in ARMS}
        matched = arms["matched"]
        for arm, episodes in arms.items():
            match_cases(matched, episodes)
            for instruction in ("all", *(label.value for label in Instruction)):
                selected = [
                    key
                    for key, row in matched.items()
                    if instruction in ("all", row["requested_instruction"])
                ]
                if selected:
                    stats = summarize(
                        [episodes[key] for key in selected], [matched[key] for key in selected]
                    )
                    results.append(
                        {"training_seed": seed, "arm": arm, "group": instruction, **stats}
                    )
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    with metadata_path.open("x", encoding="utf-8") as stream:
        json.dump(
            {"git": git, "wall_clock_seconds": perf_counter() - started},
            stream,
            indent=2,
            allow_nan=False,
        )
        stream.write("\n")


if __name__ == "__main__":
    main()
