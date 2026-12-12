"""Select or test a Pure Pursuit gain on separate sets of paired scenarios."""

import argparse
import csv
import json
from math import isclose
from pathlib import Path
from statistics import mean
from time import perf_counter

from hwil.config import git_provenance, load_config
from hwil.eval_report import exact_mcnemar, match_cases
from hwil.language import Instruction

REPO = Path(__file__).resolve().parents[1]
CANDIDATES = ("gain07", "gain09")
LOOKAHEAD_GAINS = {"default": 0.5, "gain07": 0.7, "gain09": 0.9}
SEEDS = {"selection": range(200000, 200100), "test": range(100000, 100100)}
LANE_LABELS = (Instruction.LANE_LEFT, Instruction.LANE_RIGHT)
OTHER_LABELS = (Instruction.KEEP_LANE, Instruction.SLOW_DOWN, Instruction.SPEED_UP)
GROUPS = {
    "all": None,
    "lane_changes": LANE_LABELS,
    **{label.value: (label,) for label in (*LANE_LABELS, *OTHER_LABELS)},
}


def read_provenance(directory: Path, arm: str) -> dict:
    """Validate and extract split and checkpoint hashes from one arm's run config."""
    payload = load_config(directory / "config.yaml")
    config = payload.get("config")
    if not isinstance(config, dict):
        raise ValueError(f"Missing run config in {directory}")
    controller = config.get("controller")
    gain = controller.get("lookahead_gain_s") if isinstance(controller, dict) else None
    if (
        isinstance(gain, bool)
        or not isinstance(gain, int | float)
        or not isclose(float(gain), LOOKAHEAD_GAINS[arm], rel_tol=0.0, abs_tol=1e-9)
    ):
        raise ValueError(f"Unexpected lookahead_gain_s for {arm} in {directory}: {gain!r}")
    if config.get("display_driver") != "offscreen":
        raise ValueError(f"Expected offscreen display_driver in {directory}")
    split_sha256 = config.get("split_sha256")
    if not isinstance(split_sha256, str) or not split_sha256:
        raise ValueError(f"Missing split_sha256 in {directory}")
    checkpoints = config.get("checkpoint_sha256")
    if (
        not isinstance(checkpoints, dict)
        or checkpoints.keys() != {"language", "baseline"}
        or any(not isinstance(value, str) or not value for value in checkpoints.values())
    ):
        raise ValueError(f"Missing checkpoint_sha256 in {directory}")
    return {"split_sha256": split_sha256, "checkpoint_sha256": checkpoints}


def read_episodes(directory: Path, training_seed: int, seeds: range) -> dict[int, dict]:
    """Load and validate one arm's ``episodes.csv`` keyed by environment seed."""
    with (directory / "episodes.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    episodes = {int(row["seed"]): row for row in rows}
    if len(rows) != len(episodes) or episodes.keys() != set(seeds):
        raise ValueError(f"Expected exactly the reserved seeds in {directory}")
    if any(row["mode"] != "correct" or int(row["training_seed"]) != training_seed for row in rows):
        raise ValueError(f"Unexpected rollout mode or checkpoint seed in {directory}")
    return episodes


def summarize(episodes: list[dict], control: list[dict], arm: str, seed: int | str) -> list[dict]:
    """Compute per-group following, safety, and exact McNemar metrics against ``control``."""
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
        p = exact_mcnemar(gains, losses)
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
    """Verify paired provenance across training seeds and aggregate per-seed and pooled rows."""
    pooled = {arm: [] for arm in arms}
    output = []
    expected_split: str | None = None
    seen_checkpoints: set[tuple[str, str]] = set()
    for seed in (0, 1, 2):
        provenance = {arm: read_provenance(directory / arm / f"seed{seed}", arm) for arm in arms}
        default_checkpoints = provenance["default"]["checkpoint_sha256"]
        checkpoint_pair = (default_checkpoints["language"], default_checkpoints["baseline"])
        if checkpoint_pair in seen_checkpoints:
            raise ValueError(f"Duplicate checkpoint_sha256 across training seeds at seed {seed}")
        seen_checkpoints.add(checkpoint_pair)
        for arm, meta in provenance.items():
            if expected_split is None:
                expected_split = meta["split_sha256"]
            elif meta["split_sha256"] != expected_split:
                raise ValueError(f"Mismatched split_sha256 for {arm} seed {seed} in {directory}")
            if meta["checkpoint_sha256"] != default_checkpoints:
                raise ValueError(
                    f"Mismatched checkpoint_sha256 for {arm} seed {seed} in {directory}"
                )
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
    """Select the candidate gain maximizing pooled lane-change following, then fewer collisions."""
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
    started = perf_counter()
    git = git_provenance(REPO)
    arms = ("default", *CANDIDATES) if selecting else ("default", args.candidate)
    rows = aggregate(args.eval_dir, arms, SEEDS[args.stage])
    pending = args.output.with_suffix(".csv.partial")
    with pending.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(args.output)
    metadata_path = args.output.with_name(f"{args.output.name}.meta.json")
    pending_meta = metadata_path.with_suffix(".json.partial")
    with pending_meta.open("w", encoding="utf-8") as stream:
        json.dump(
            {"git": git, "wall_clock_seconds": perf_counter() - started},
            stream,
            indent=2,
            allow_nan=False,
        )
        stream.write("\n")
    pending_meta.replace(metadata_path)
    if selecting:
        print(select_gain(rows))


if __name__ == "__main__":
    main()
