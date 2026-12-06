import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from hwil.config import load_config
from hwil.dataset import compute_file_sha256
from hwil.language import Instruction, WordTokenizer
from hwil.split import save_split
from scripts.label_instructions import label_dataset


def test_label_dataset_preserves_split_and_fits_only_train_paraphrases(tmp_path):
    dataset = tmp_path / "datasets" / "v1"
    split_path = dataset / "splits" / "split.json"
    split_path.parent.mkdir(parents=True)
    save_split({"train": [0], "val": [1], "test": [2]}, split_path)

    ego = np.zeros((5, 6), dtype=np.float32)
    ego[:, 3] = 20.0
    lane_ids = [[1, 1, 1, 1, 1], [1, 1, 0, 0, 0], [1, 1, 1, 2, 2]]
    input_paths = [split_path]
    for episode_id, lanes in enumerate(lane_ids):
        episode_path = dataset / f"episode_{episode_id:06d}.npz"
        np.savez(episode_path, ego=ego, ego_lane_index=np.array(lanes, dtype=np.int32))
        input_paths.append(episode_path)
    source_digests = [compute_file_sha256(path) for path in input_paths]

    project = Path(__file__).resolve().parents[1]
    config = load_config(project / "configs/language.yaml")
    config["paraphrases"]["held_out"]["LANE_RIGHT"] = ["Onlyheldout phrase"]
    config_path = tmp_path / "language.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    (tmp_path / config["dataset_config"]).write_text(
        "data: {version: v1}\nsequence: {history_frames: 2, prediction_steps: 2}\n",
        encoding="utf-8",
    )

    report = tmp_path / "results" / "labels.md"
    result = label_dataset(config_path, tmp_path, report)
    output = dataset / "language"

    for name, episode_id, expected in [
        ("train", 0, [Instruction.KEEP_LANE, Instruction.KEEP_LANE]),
        ("val", 1, [Instruction.LANE_LEFT, Instruction.KEEP_LANE]),
        ("test", 2, [Instruction.LANE_RIGHT, Instruction.LANE_RIGHT]),
    ]:
        with np.load(output / f"{name}.npz", allow_pickle=False) as labels:
            assert labels["episode_id"].tolist() == [episode_id, episode_id]
            assert labels["t"].tolist() == [1, 2]
            assert labels["instruction"].tolist() == expected
            pool = config["paraphrases"]["held_out" if name == "test" else "train"]
            for instruction, text in zip(expected, labels["text"], strict=True):
                assert text in pool[instruction]
        assert sum(result["counts"][name].values()) == 2

    tokenizer = WordTokenizer.load(output / "tokenizer.json")
    ids, mask = tokenizer.encode("Onlyheldout")
    assert ids[mask].tolist() == [WordTokenizer.UNK_ID]
    assert "| `KEEP_LANE` | 2 | 1 | 0 | 3 |" in report.read_text(encoding="utf-8")
    run_config = load_config(output / "config.yaml")
    assert run_config["config"]["split_file_sha256"] == source_digests[0]
    assert [compute_file_sha256(path) for path in input_paths] == source_digests


def test_label_dataset_rejects_mixed_ids_before_export(tmp_path):
    dataset = tmp_path / "datasets" / "v1"
    split = dataset / "splits" / "split.json"
    split.parent.mkdir(parents=True)
    split.write_text(
        json.dumps(
            {"seed": 0, "fractions": None, "train": [0], "val": [], "test": ["episode_000000"]}
        ),
        encoding="utf-8",
    )
    np.savez(dataset / "episode_000000.npz", ego=np.zeros((15, 6)), ego_lane_index=np.zeros(15))
    config = Path(__file__).resolve().parents[1] / "configs" / "language.yaml"

    with pytest.raises(ValueError, match="leakage"):
        label_dataset(config, tmp_path, tmp_path / "report.md")
    assert not (dataset / "language").exists()
