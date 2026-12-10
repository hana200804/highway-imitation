from hwil.eval_report import exact_mcnemar
from scripts.report_paired_maneuvers import paired_summary


def test_exact_mcnemar_uses_only_discordant_pairs():
    assert exact_mcnemar(0, 0) == 1
    assert exact_mcnemar(5, 5) == 1
    assert exact_mcnemar(6, 0) == exact_mcnemar(0, 6) == 0.03125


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
