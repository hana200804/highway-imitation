import csv
import sys

import pytest

from hwil.eval_report import exact_mcnemar
from scripts import report_paired_maneuvers as report
from scripts.report_paired_maneuvers import paired_summary


def test_exact_mcnemar_uses_only_discordant_pairs():
    assert exact_mcnemar(0, 0) == 1
    assert exact_mcnemar(5, 5) == 1
    assert exact_mcnemar(6, 0) == exact_mcnemar(0, 6) == 0.03125


@pytest.mark.parametrize(("wins", "losses"), [(-1, 0), (0, -1), (-1, -1)])
def test_exact_mcnemar_rejects_negative_counts(wins, losses):
    with pytest.raises(ValueError, match="nonnegative"):
        exact_mcnemar(wins, losses)


def test_paired_summary_uses_accepted_maneuvers_and_counts_early_crashes():
    control = {
        "requested_instruction": "SPEED_UP",
        "instruction_accepted": "True",
        "followed": "False",
        "crashed": "False",
        "distance_m": "18",
        "fallback_count": "1",
        "safety_checks": "2",
    }
    candidate = {**control, "followed": "True"}
    early_crash = {
        **control,
        "requested_instruction": "",
        "instruction_accepted": "False",
        "crashed": "True",
        "distance_m": "2",
    }
    rows = paired_summary([control, early_crash], [candidate, early_crash], ("A", "B"))
    by_group = {(row["arm"], row["group"]): row for row in rows}
    assert by_group["B", "SPEED_UP"]["candidate_only"] == 1
    assert by_group["B", "SPEED_UP"]["collisions"] == 0
    assert by_group["B", "all"]["collisions"] == 1
    assert by_group["B", "all"]["mean_distance_m"] == 10


def case(training_seed, env_seed, *, followed=False, crashed=False):
    return {
        "seed": str(env_seed),
        "training_seed": str(training_seed),
        "mode": "correct",
        "instruction_text": "Speed up",
        "requested_instruction": "SPEED_UP",
        "instruction_accepted": "True",
        "followed": str(followed),
        "crashed": str(crashed),
        "distance_m": "18",
        "fallback_count": "1",
        "safety_checks": "2",
    }


def write_cases(directory, rows):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "episodes.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"seed": "100000"}, "duplicate environment seeds"),
        ({"seed": "100002"}, "unexpected or duplicate environment seeds"),
        ({"training_seed": "4"}, "Unexpected training seed"),
        ({"mode": "empty"}, "Unexpected training seed, mode"),
        ({"requested_instruction": "INVALID"}, "requested instruction"),
    ],
)
def test_read_cases_rejects_invalid_held_out_rows(tmp_path, change, message):
    rows = [case(3, 100000), {**case(3, 100001), **change}]
    write_cases(tmp_path, rows)
    with pytest.raises(ValueError, match=message):
        report.read_cases(tmp_path, 3, range(100000, 100002))


def test_report_main_matches_cases_and_reports_new_seeds_and_pooled_results(monkeypatch, tmp_path):
    output = tmp_path / "summary.csv"
    for seed in (3, 4, 5):
        control = [case(seed, 100000), case(seed, 100001, followed=seed == 5)]
        candidate = [
            case(seed, 100001, crashed=seed == 5),
            case(seed, 100000, followed=seed in (3, 4)),
        ]
        write_cases(tmp_path / "original" / f"seed{seed}", control)
        write_cases(tmp_path / "with_gap" / f"seed{seed}", candidate)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "report_paired_maneuvers.py",
            "--eval-dir",
            str(tmp_path),
            "--output",
            str(output),
            "--control",
            "original",
            "--candidate",
            "with_gap",
            "--seed-start",
            "100000",
            "--episodes",
            "2",
            "--training-seeds",
            "3",
            "4",
            "5",
        ],
    )
    report.main()
    with output.open(encoding="utf-8", newline="") as stream:
        speedup = {
            (row["training_seed"], row["arm"]): row
            for row in csv.DictReader(stream)
            if row["group"] == "SPEED_UP"
        }
    assert set(speedup) == {
        (seed, arm) for seed in ("3", "4", "5", "pooled") for arm in ("original", "with_gap")
    }
    assert speedup["3", "with_gap"]["candidate_only"] == "1"
    assert speedup["4", "with_gap"]["candidate_only"] == "1"
    assert speedup["5", "with_gap"]["control_only"] == "1"
    assert speedup["5", "with_gap"]["collisions"] == "1"
    assert speedup["pooled", "original"]["followed"] == "1"
    pooled = speedup["pooled", "with_gap"]
    assert (
        pooled["accepted"],
        pooled["followed"],
        pooled["candidate_only"],
        pooled["control_only"],
    ) == ("6", "2", "2", "1")
