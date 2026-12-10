from scripts.report_lane_lookahead import SEEDS, select_gain, summarize


def test_lane_lookahead_uses_disjoint_selection_and_test_scenarios():
    assert len(SEEDS["selection"]) == len(SEEDS["test"]) == 100
    assert not set(SEEDS["selection"]).intersection(SEEDS["test"])


def test_select_gain_prefers_completion_then_fewer_collisions_then_smaller_gain():
    rows = [
        {"arm": arm, "group": group, "training_seed": "pooled", **score}
        for arm, group, score in (
            ("gain07", "lane_changes", {"followed": 10}),
            ("gain09", "lane_changes", {"followed": 11}),
            ("gain07", "all", {"collisions": 4}),
            ("gain09", "all", {"collisions": 1}),
        )
    ]
    assert select_gain(rows) == "gain09"
    rows[0]["followed"] = 12
    assert select_gain(rows) == "gain07"
    rows[0]["followed"] = 11
    assert select_gain(rows) == "gain09"
    rows[3]["collisions"] = 4
    assert select_gain(rows) == "gain07"


def test_lane_changes_use_exact_mcnemar_on_accepted_pairs():
    a = {
        "requested_instruction": "LANE_LEFT",
        "instruction_accepted": "True",
        "followed": "False",
        "crashed": "False",
        "distance_m": "1.5",
        "fallback_count": "0",
        "safety_checks": "1",
    }
    b = {**a, "followed": "True"}
    rows = summarize([b] * 6, [a] * 6, "gain07", 0)
    lane_changes = next(row for row in rows if row["group"] == "lane_changes")
    assert lane_changes["candidate_only"] == 6
    assert lane_changes["default_only"] == 0
    assert lane_changes["exact_mcnemar_p"] == 0.03125
