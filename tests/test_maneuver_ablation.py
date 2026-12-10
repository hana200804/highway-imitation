"""Synthetic checks for the paired maneuver ablation."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from hwil.config import load_config
from hwil.dataset import Normalizer, compute_file_sha256
from hwil.language import Instruction, WordTokenizer
from hwil.language_dataset import INSTRUCTIONS
from hwil.split import save_split
from scripts import report_maneuver_ablation as report
from scripts.finetune_maneuver_ablation import (
    CONFIG,
    load_training_subset,
    maneuver_sampling_weights,
)


def test_training_subset_uses_only_selected_train_episodes_and_their_windows(tmp_path):
    split = {"train": [8, 3, 5, 1], "val": [2], "test": [4]}
    split_file = save_split(split, tmp_path / "splits" / "split.json")
    split_hash = compute_file_sha256(split_file)
    Normalizer.from_dict(
        {
            "data_version": "synthetic",
            "split_file_sha256": split_hash,
            "std_floor": 0.01,
            "ego": {"mean": [0.0] * 6, "std": [1.0] * 6},
            "nbr": {"mean": [0.0] * 6, "std": [1.0] * 6},
            "target": {"mean": [0.0] * 2, "std": [1.0] * 2},
        }
    ).save(split_file.parent / "normalizer.json")
    normalizer = Normalizer.load(split_file.parent / "normalizer.json")
    episode_ids = [*split["train"], *split["val"], *split["test"]]
    for episode_id in episode_ids:
        np.savez(
            tmp_path / f"episode_{episode_id:06d}.npz",
            t=np.array([0.2, 0.4, 0.6]),
            ego=np.zeros((3, 6), dtype=np.float32),
            neighbors=np.zeros((3, 1, 5), dtype=np.float32),
            neighbor_mask=np.zeros((3, 1), dtype=bool),
        )
    annotations = load_config(Path(__file__).resolve().parents[1] / "configs" / "language.yaml")
    sequence = {"history_frames": 2, "prediction_steps": 1}
    annotations.update(split_file_sha256=split_hash, data_version="synthetic", sequence=sequence)
    phrases = annotations["paraphrases"]["train"]
    tokenizer = WordTokenizer.fit(phrases, **annotations["tokenizer"])
    language = tmp_path / "language"
    language.mkdir()
    tokenizer.save(language / "tokenizer.json")
    (language / "config.yaml").write_text(yaml.safe_dump({"config": annotations}), encoding="utf-8")
    # Include extra annotation rows to check that only selected episode IDs are joined.
    labels = [Instruction.LANE_RIGHT, Instruction.SPEED_UP] * 3
    np.savez(
        language / "train.npz",
        episode_id=episode_ids,
        t=[1] * len(episode_ids),
        instruction=labels,
        text=[phrases[label][0] for label in labels],
    )
    checkpoint = {
        "run_config": {
            "seed": 0,
            "data": {"version": "synthetic", "neighbors": 1},
            "sequence": sequence,
            "language": {"annotations": annotations, "instruction_dropout": 0.0},
        },
        "normalization_stats": normalizer.to_dict(),
        "split_file_sha256": split_hash,
        "tokenizer": tokenizer.to_dict(),
    }
    seed = load_config(CONFIG)["subset_seed"]
    data, selected = load_training_subset(tmp_path, checkpoint, 2, subset_seed=seed)
    assert selected == [8, 1]
    assert data.windows.raw_windows.episode_id.tolist() == selected
    assert data.labels.tolist() == [
        INSTRUCTIONS.index(Instruction.LANE_RIGHT),
        INSTRUCTIONS.index(Instruction.SPEED_UP),
    ]
    with pytest.raises(ValueError, match="1 to 4 training episodes"):
        load_training_subset(tmp_path, checkpoint, 5, subset_seed=seed)


def test_sampling_multiplier_changes_only_target_class_weights():
    settings = load_config(CONFIG)
    target_labels = settings["target_labels"]
    stay, right, accelerate = (
        INSTRUCTIONS.index(label)
        for label in (Instruction.KEEP_LANE, Instruction.LANE_RIGHT, Instruction.SPEED_UP)
    )
    labels = np.array([stay, stay, stay, stay, right, right, accelerate])
    matched, counts = maneuver_sampling_weights(labels, target_labels, 0.5, 1.0)
    targeted, targeted_counts = maneuver_sampling_weights(
        labels, target_labels, 0.5, settings["target_multiplier"]
    )
    np.testing.assert_array_equal(counts[[stay, right, accelerate]], [4, 2, 1])
    np.testing.assert_array_equal(counts, targeted_counts)
    np.testing.assert_allclose(matched, [0.5] * 4 + [1 / np.sqrt(2)] * 2 + [1.0])
    np.testing.assert_array_equal(targeted / matched, [1.0] * 4 + [4.0] * 3)
    with pytest.raises(ValueError, match="every target maneuver"):
        maneuver_sampling_weights(labels[:-1], target_labels, 0.5, 4.0)


def episode_row(followed=False):
    return {
        "training_seed": "0",
        "instruction_text": "Shift right",
        "requested_instruction": "LANE_RIGHT",
        "instruction_accepted": "True",
        "followed": str(followed),
        "crashed": "False",
        "safety_checks": "3",
        "fallback_count": "1",
        "distance_m": "5.0",
    }


@pytest.mark.parametrize(
    ("field", "message"),
    [
        (None, "same environment seeds"),
        ("training_seed", "different requests on environment seed 10"),
        ("instruction_text", "different requests on environment seed 10"),
        ("requested_instruction", "different requests on environment seed 10"),
        ("instruction_accepted", "different requests on environment seed 10"),
    ],
)
def test_match_cases_rejects_changed_environment_or_request(field, message):
    reference = {10: episode_row()}
    candidate = {10: episode_row(followed=True)}
    report.match_cases(reference, candidate)
    if field is None:
        candidate = {20: candidate[10]}
    else:
        candidate[10][field] = "different"
    with pytest.raises(ValueError, match=message):
        report.match_cases(reference, candidate)


def test_report_tallies_paired_wins_and_losses_by_seed(tmp_path, monkeypatch):
    matched = {10: episode_row(True), 20: episode_row(True), 30: episode_row(), 40: episode_row()}
    targeted = {30: episode_row(True), 20: episode_row(True), 40: episode_row(), 10: episode_row()}
    path = tmp_path / "summary.csv"
    monkeypatch.setattr(
        report,
        "read_episodes",
        lambda directory, seed: targeted if directory.parent.name == "targeted" else matched,
    )
    git = {"commit": "abc123", "dirty": False}
    monkeypatch.setattr(report, "git_provenance", lambda repo: git)
    monkeypatch.setattr(
        sys,
        "argv",
        ["report_maneuver_ablation.py", "--eval-dir", str(tmp_path), "--output", str(path)],
    )
    report.main()
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3 * len(report.ARMS) * 2
    for row in rows:
        assert row["episodes"] == "4"
        assert row["followed"] == "2"
        expected = "1" if row["arm"] == "targeted" else "0"
        assert row["wins_vs_matched"] == row["losses_vs_matched"] == expected
    metadata = json.loads((tmp_path / "summary.csv.meta.json").read_text(encoding="utf-8"))
    assert metadata["git"] == git
    assert metadata["wall_clock_seconds"] >= 0
