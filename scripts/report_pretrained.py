"""Summarize pretrained encoder measurements and apply the experiment gates."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from hwil.config import Config, load_config, load_inherited_config

if __package__:
    from .report_language import (
        LABELS,
        mcnemar_maneuvers,
        read_rows,
        summarize_closed,
        summarize_open,
    )
else:
    from report_language import (
        LABELS,
        mcnemar_maneuvers,
        read_rows,
        summarize_closed,
        summarize_open,
    )

REPO = Path(__file__).resolve().parents[1]
PROVENANCE_KEYS = ("model_id", "revision", "embedding_sha256")


def _extract_provenance(record: Config, source: Path | str) -> Config:
    raw = record.get("embedding_provenance")
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"Missing embedding_provenance in {source}")
    normalized = {}
    for modality, details in sorted(raw.items()):
        if not isinstance(details, dict):
            raise ValueError(f"Invalid embedding_provenance for {modality} in {source}")
        entry = {}
        for key in PROVENANCE_KEYS:
            value = details.get(key)
            if not isinstance(value, str) or not value:
                raise ValueError(f"Missing {key} in {modality} embedding_provenance in {source}")
            entry[key] = value
        normalized[modality] = entry
    return normalized


def _consistent_provenance(records: list[tuple[Config, Path | str]]) -> Config:
    if not records:
        raise ValueError("No runs to verify embedding_provenance")
    expected = _extract_provenance(*records[0])
    for record, source in records[1:]:
        if _extract_provenance(record, source) != expected:
            raise ValueError(f"Inconsistent embedding_provenance in {source}")
    return expected


def vision_summary(runs: Path, settings: Config) -> tuple[list[Config], Config]:
    """Aggregate frozen-vision seed metrics and evaluate the test-ADE competitiveness gate."""
    rows = []
    measurements = []
    for seed in settings["training_seeds"]:
        run = runs / "pixels_speed" / f"seed{seed}" / "final_metrics.json"
        measurement = json.loads(run.read_text(encoding="utf-8"))
        if measurement["seed"] != seed:
            raise ValueError(f"Unexpected training seed in {run}")
        measurements.append((measurement, run))
    provenance = _consistent_provenance(measurements)
    if "vision" not in provenance:
        raise ValueError("Vision runs must record vision embedding_provenance")
    provenance_json = json.dumps(provenance, sort_keys=True)
    for measurement, _ in measurements:
        rows.append(
            {
                "scope": "vision_seed",
                **{
                    key: value
                    for key, value in measurement.items()
                    if key != "embedding_provenance"
                },
                "git": measurement["git"]["commit"],
                "embedding_provenance": provenance_json,
            }
        )
    scores = [row["test_ade_m"] for row in rows]
    limit = settings["vision_test_ade_max_m"]
    summary = {
        "scope": "vision_gate",
        "test_ade_m_mean": mean(scores),
        "test_ade_m_std": stdev(scores),
        "exp23_test_ade_m": limit,
        "competitive": mean(scores) <= limit,
        "embedding_provenance": provenance,
    }
    gate_row = {**summary, "embedding_provenance": provenance_json}
    return [*rows, gate_row], summary


def _with_fallback(summary: Config, episodes: list[Config]) -> Config:
    label = summary["label"]
    selected = [
        row
        for row in episodes
        if row["mode"] == summary["mode"]
        and (
            label == "all"
            or (label == "maneuvers" and row["requested_instruction"] in LABELS[1:])
            or row["requested_instruction"] == label
        )
    ]
    return {
        **summary,
        "fallback_count": sum(int(row["fallback_count"]) for row in selected),
        "safety_checks": sum(int(row["safety_checks"]) for row in selected),
    }


def language_summary(
    open_run: Path, closed_run: Path, settings: Config
) -> tuple[list[Config], Config]:
    """Aggregate frozen-text open/closed-loop runs and evaluate the maneuver McNemar gate."""
    open_config_path = open_run / "config.yaml"
    closed_config_path = closed_run / "config.yaml"
    training_path = open_run / "training.json"
    open_config = load_config(open_config_path)["config"]
    closed_config = load_config(closed_config_path)["config"]
    training_runs = json.loads(training_path.read_text(encoding="utf-8"))
    provenance = _consistent_provenance(
        [
            *((row, f"{training_path}[seed{row['seed']}]") for row in training_runs),
            (open_config, open_config_path),
            (closed_config, closed_config_path),
        ]
    )
    provenance_json = json.dumps(provenance, sort_keys=True)
    open_results = summarize_open(
        read_rows(open_run / "open_loop.csv"), open_config["training_seeds"]
    )
    episodes = read_rows(closed_run / "episodes.csv")
    closed_results = [
        _with_fallback(row, episodes) if row["scope"] == "closed_loop" else row
        for row in summarize_closed(episodes, closed_config)
    ]
    pairs = mcnemar_maneuvers(episodes)
    maneuvers = {
        row["mode"]: row
        for row in closed_results
        if row.get("label") == "maneuvers" and row["scope"] == "closed_loop"
    }
    alpha = settings["text_mcnemar_alpha"]
    passed = all(
        maneuvers["correct"]["followed"] > maneuvers[pair["mode"]]["followed"]
        and pair["p_value"] is not None
        and pair["p_value"] < alpha
        for pair in pairs
    )
    training = [
        {
            "scope": "training",
            "training_seed": row["seed"],
            "train_seconds": row["train_seconds"],
            "best_epoch": row["best_epoch"],
            "git": row["git"]["commit"],
        }
        for row in training_runs
    ]
    wall = {
        f"{name}_seconds": float((path / "wall_clock_seconds.txt").read_text(encoding="utf-8"))
        for name, path in (("open_loop", open_run), ("closed_loop", closed_run))
    }
    reference = [
        {**row, "scope": f"exp24_{row['scope']}"}
        for row in read_rows(REPO / "results" / "language_pixels_v2.csv")
        if row["label"] == "maneuvers"
        and (row["split"] == "test" or row["scope"] in ("mcnemar", "closed_loop"))
    ]
    summary = {
        "passes": passed,
        "alpha": alpha,
        "embedding_provenance": provenance,
        "maneuvers": maneuvers,
        "paired": pairs,
        "training": training,
        "wall": wall,
        "test_open_loop": [row for row in open_results if row["split"] == "test"],
        "exp24_reference": reference,
    }
    return [
        *training,
        *open_results,
        *closed_results,
        *pairs,
        *reference,
        {
            "scope": "gate",
            "passes": passed,
            "alpha": alpha,
            "embedding_provenance": provenance_json,
            **wall,
        },
    ], summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=REPO / "configs" / "eval_siglip.yaml", type=Path)
    parser.add_argument("--vision-runs", type=Path)
    parser.add_argument("--open-run", type=Path)
    parser.add_argument("--closed-run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    settings = load_inherited_config(args.config)
    if args.vision_runs and not (args.open_run or args.closed_run):
        rows, summary = vision_summary(args.vision_runs, settings)
    elif not args.vision_runs and args.open_run and args.closed_run:
        rows, summary = language_summary(args.open_run, args.closed_run, settings)
    else:
        parser.error("Specify either --vision-runs or both --open-run and --closed-run")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    args.output.with_suffix(".json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
