import csv
import json
import sys

import pytest
import yaml

from hwil.dataset import Normalizer, compute_file_sha256
from hwil.split import save_split
from scripts import eval_maneuver_ablation as evaluate
from scripts import report_lane_lookahead as report
from scripts.report_lane_lookahead import (
    GROUPS,
    LOOKAHEAD_GAINS,
    SEEDS,
    aggregate,
    read_episodes,
    read_provenance,
    select_gain,
    summarize,
)


def episode_row(
    training_seed: int,
    env_seed: int,
    *,
    instruction: str = "LANE_LEFT",
    followed: bool = False,
    crashed: bool = False,
    mode: str = "correct",
) -> dict[str, str]:
    return {
        "seed": str(env_seed),
        "training_seed": str(training_seed),
        "mode": mode,
        "instruction_text": f"Do {instruction}",
        "requested_instruction": instruction,
        "instruction_accepted": "True",
        "followed": str(followed),
        "crashed": str(crashed),
        "distance_m": "12.5",
        "fallback_count": "1",
        "safety_checks": "2",
    }


def write_run(
    directory,
    rows: list[dict[str, str]],
    *,
    arm: str = "default",
    seed: int = 0,
    gain: float | None = None,
    display_driver: str = "offscreen",
    split_sha256: str = "split-hash-v2",
    checkpoints: dict[str, str] | None = None,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "episodes.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    config = {
        "config": {
            "controller": {"lookahead_gain_s": LOOKAHEAD_GAINS[arm] if gain is None else gain},
            "display_driver": display_driver,
            "split_sha256": split_sha256,
            "checkpoint_sha256": (
                {"language": f"lang-{seed}", "baseline": f"base-{seed}"}
                if checkpoints is None
                else checkpoints
            ),
        },
        "git": {"commit": "abc123", "dirty": False},
    }
    (directory / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")


def test_lane_lookahead_uses_disjoint_selection_and_test_scenarios():
    assert len(SEEDS["selection"]) == len(SEEDS["test"]) == 100
    assert not set(SEEDS["selection"]).intersection(SEEDS["test"])
    assert {"KEEP_LANE", "SLOW_DOWN", "SPEED_UP"}.issubset(GROUPS)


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


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"seed": "100000"}, "reserved seeds"),
        ({"seed": "100005"}, "reserved seeds"),
        ({"mode": "empty"}, "rollout mode or checkpoint seed"),
        ({"training_seed": "2"}, "rollout mode or checkpoint seed"),
    ],
)
def test_read_episodes_validates_seed_range_mode_and_training_seed(tmp_path, change, message):
    rows = [episode_row(1, 100000), episode_row(1, 100001)]
    write_run(tmp_path / "valid", rows, seed=1)
    loaded = read_episodes(tmp_path / "valid", 1, range(100000, 100002))
    assert set(loaded) == {100000, 100001}

    bad_rows = [rows[0], {**rows[1], **change}]
    write_run(tmp_path / "invalid", bad_rows, seed=1)
    with pytest.raises(ValueError, match=message):
        read_episodes(tmp_path / "invalid", 1, range(100000, 100002))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"gain": 0.5}, "lookahead_gain_s"),
        ({"gain": True}, "lookahead_gain_s"),
        ({"display_driver": "windows"}, "offscreen"),
        ({"split_sha256": ""}, "split_sha256"),
        ({"checkpoints": {"language": "only-one"}}, "checkpoint_sha256"),
    ],
)
def test_read_provenance_rejects_invalid_config(tmp_path, kwargs, message):
    write_run(tmp_path, [episode_row(0, 100000)], arm="gain09", seed=0, **kwargs)
    with pytest.raises(ValueError, match=message):
        read_provenance(tmp_path, "gain09")


def test_aggregate_pairs_all_classes_and_enforces_matching_cases_and_provenance(tmp_path):
    seeds = range(100000, 100005)
    labels = ("LANE_LEFT", "LANE_RIGHT", "KEEP_LANE", "SLOW_DOWN", "SPEED_UP")
    for seed in (0, 1, 2):
        default_rows = [
            episode_row(seed, env_seed, instruction=label, followed=(label == "SLOW_DOWN"))
            for env_seed, label in zip(seeds, labels, strict=True)
        ]
        # Reverse row order to verify pairing keys by environment seed, not CSV row order.
        candidate_rows = [
            episode_row(
                seed,
                env_seed,
                instruction=label,
                followed=(label in ("LANE_LEFT", "SLOW_DOWN")),
                crashed=(label == "SPEED_UP" and seed == 0),
            )
            for env_seed, label in reversed(list(zip(seeds, labels, strict=True)))
        ]
        write_run(tmp_path / "default" / f"seed{seed}", default_rows, arm="default", seed=seed)
        write_run(tmp_path / "gain09" / f"seed{seed}", candidate_rows, arm="gain09", seed=seed)

    rows = aggregate(tmp_path, ("default", "gain09"), seeds)
    pooled = {(row["arm"], row["group"]): row for row in rows if row["training_seed"] == "pooled"}
    assert set(group for _, group in pooled) == set(GROUPS)
    assert pooled["gain09", "LANE_LEFT"]["candidate_only"] == 3
    assert pooled["gain09", "LANE_LEFT"]["default_only"] == 0
    assert pooled["gain09", "SPEED_UP"]["collisions"] == 1
    assert pooled["gain09", "KEEP_LANE"]["followed"] == 0
    assert pooled["gain09", "SLOW_DOWN"]["followed"] == 3

    # Corrupting a request on one episode triggers match_cases.
    broken = [
        episode_row(0, env_seed, instruction="KEEP_LANE" if env_seed == 100000 else label)
        for env_seed, label in zip(seeds, labels, strict=True)
    ]
    write_run(tmp_path / "gain09" / "seed0", broken, arm="gain09", seed=0)
    with pytest.raises(ValueError, match="different requests on environment seed 100000"):
        aggregate(tmp_path, ("default", "gain09"), seeds)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"split_sha256": "other-split"}, "Mismatched split_sha256"),
        (
            {"checkpoints": {"language": "other-lang", "baseline": "base-1"}},
            "Mismatched checkpoint_sha256",
        ),
    ],
)
def test_aggregate_rejects_mismatched_provenance_across_arms(tmp_path, override, message):
    seeds = range(100000, 100002)
    for seed in (0, 1, 2):
        rows = [episode_row(seed, s) for s in seeds]
        write_run(tmp_path / "default" / f"seed{seed}", rows, arm="default", seed=seed)
        kwargs = override if seed == 1 else {}
        write_run(tmp_path / "gain09" / f"seed{seed}", rows, arm="gain09", seed=seed, **kwargs)
    with pytest.raises(ValueError, match=message):
        aggregate(tmp_path, ("default", "gain09"), seeds)


def test_report_main_writes_csv_and_meta_json(tmp_path, monkeypatch):
    eval_dir = tmp_path / "runs"
    output = tmp_path / "test.csv"
    seeds = range(100000, 100002)
    for seed in (0, 1, 2):
        rows = [episode_row(seed, s, instruction="LANE_LEFT") for s in seeds]
        write_run(eval_dir / "default" / f"seed{seed}", rows, arm="default", seed=seed)
        write_run(eval_dir / "gain09" / f"seed{seed}", rows, arm="gain09", seed=seed)
    monkeypatch.setitem(report.SEEDS, "test", seeds)
    git = {"commit": "deadbeef", "dirty": False}
    monkeypatch.setattr(report, "git_provenance", lambda repo: git)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "report_lane_lookahead.py",
            "--stage",
            "test",
            "--candidate",
            "gain09",
            "--eval-dir",
            str(eval_dir),
            "--output",
            str(output),
        ],
    )
    report.main()
    assert output.exists()
    metadata = json.loads((tmp_path / "test.csv.meta.json").read_text(encoding="utf-8"))
    assert metadata["git"] == git
    assert metadata["wall_clock_seconds"] >= 0


def _prepare_eval_inputs(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset"
    split = save_split({"train": [0], "val": [1], "test": [2]}, dataset / "splits" / "split.json")
    (dataset / "metadata.json").write_text('{"episodes": [{"seed": 0}]}', encoding="utf-8")
    Normalizer.from_dict(
        {
            "data_version": "v2-pixels",
            "split_file_sha256": compute_file_sha256(split),
            "std_floor": 0.01,
            "ego": {"mean": [0.0] * 6, "std": [1.0] * 6},
            "nbr": {"mean": [0.0] * 6, "std": [1.0] * 6},
            "target": {"mean": [0.0] * 2, "std": [1.0] * 2},
        }
    ).save(split.parent / "normalizer.json")
    paths = {role: tmp_path / f"{role}.pt" for role in ("language", "baseline")}
    for role, path in paths.items():
        path.write_bytes(role.encode())
    monkeypatch.setattr(evaluate.pygame.display, "init", lambda: None)
    monkeypatch.setattr(evaluate.pygame.display, "get_driver", lambda: "offscreen")
    monkeypatch.setattr(evaluate.torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(evaluate, "held_out_seeds", lambda *args: range(200000, 200002))
    return dataset, paths


@pytest.mark.parametrize(
    "payload",
    [
        {"safety": {}},
        {"controller": {"lookahead_gain_s": 0.9}, "safety": {}},
        {"controller": 0.9},
        {"controller": {"min_lookahead_m": 8.0}},
        {"controller": {"lookahead_gain_s": 0.9, "kp": 2.0}},
    ],
)
def test_eval_cli_rejects_invalid_lookahead_config_keys(tmp_path, monkeypatch, capsys, payload):
    config_file = tmp_path / "bad_lookahead.yaml"
    config_file.write_text(yaml.safe_dump(payload), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_maneuver_ablation.py",
            "--dataset",
            str(tmp_path / "dataset"),
            "--checkpoint",
            str(tmp_path / "language.pt"),
            "--no-language-checkpoint",
            str(tmp_path / "baseline.pt"),
            "--seed",
            "0",
            "--lookahead-config",
            str(config_file),
            "--output",
            str(tmp_path / "out"),
        ],
    )
    with pytest.raises(SystemExit) as exc:
        evaluate.main()
    assert exc.value.code == 2
    assert "controller.lookahead_gain_s" in capsys.readouterr().err


def test_eval_cli_applies_valid_lookahead_config_and_seed_start(tmp_path, monkeypatch):
    dataset, paths = _prepare_eval_inputs(tmp_path, monkeypatch)
    config_file = tmp_path / "lookahead.yaml"
    config_file.write_text(yaml.safe_dump({"controller": {"lookahead_gain_s": 0.9}}), "utf-8")
    captured = {}

    def fake_rows(checkpoints, config, normalizer, env_seeds, *, modes):
        captured["gain"] = config["controller"]["lookahead_gain_s"]
        captured["seed_start"] = config["evaluation"]["seed_start"]
        return ({"seed": seed} for seed in env_seeds)

    monkeypatch.setattr(evaluate, "closed_loop_rows", fake_rows)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_maneuver_ablation.py",
            "--dataset",
            str(dataset),
            "--checkpoint",
            str(paths["language"]),
            "--no-language-checkpoint",
            str(paths["baseline"]),
            "--seed",
            "0",
            "--seed-start",
            "200000",
            "--lookahead-config",
            str(config_file),
            "--output",
            str(tmp_path / "out"),
        ],
    )
    evaluate.main()
    assert captured == {"gain": 0.9, "seed_start": 200000}
