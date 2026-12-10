"""Check the EXP-26 data and update budgets without training a model."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from hwil.config import load_config
from hwil.dataset import Normalizer, compute_file_sha256
from hwil.language import Instruction, WordTokenizer
from hwil.language_dataset import INSTRUCTIONS
from hwil.split import save_split
from scripts import finetune_speedup_data as finetune

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture
def supplement_inputs(tmp_path, request):
    issue = getattr(request, "param", None)
    original_dir, supplement_dir = tmp_path / "original", tmp_path / "supplement"
    split = {"train": [100, 101], "val": [102], "test": [103]}
    save_split(
        {"train": [1], "val": [103 if issue == "overlap" else 2], "test": [3]},
        original_dir / "splits" / "split.json",
    )
    split_file = save_split(split, supplement_dir / "splits" / "split.json")
    split_hash = compute_file_sha256(split_file)
    config = {"data": {"version": "synthetic-gap"}, "speedup": {"anchor_mps": [24.0, 26.0]}}
    sequence = {"history_frames": 2, "prediction_steps": 1}
    run = {
        "seed": 0,
        "sequence": sequence,
        "data": {"neighbors": 1},
        "language": {"instruction_dropout": 0.1},
    }
    normalizer = Normalizer.from_dict(
        {
            "std_floor": 0.01,
            "ego": {"mean": [0.0] * 6, "std": [1.0] * 6},
            "nbr": {"mean": [0.0] * 6, "std": [1.0] * 6},
            "target": {"mean": [0.0] * 2, "std": [1.0] * 2},
        }
    )
    language = load_config(CONFIGS / "language.yaml")
    original = SimpleNamespace(
        tokenizer=WordTokenizer.fit(language["paraphrases"]["train"], **language["tokenizer"]),
        language_config=deepcopy(language),
        normalizer=normalizer,
    )
    if issue == "tokenizer":
        other_phrases = deepcopy(language["paraphrases"]["train"])
        other_phrases["KEEP_LANE"].append("Maintain current trajectory")
        original.tokenizer = WordTokenizer.fit(other_phrases, **language["tokenizer"])
    if issue == "oracle":
        language["labelling"]["speed_up_mps"] *= 2
    language.update(split_file_sha256=split_hash, data_version="synthetic-gap", sequence=sequence)
    language_dir = supplement_dir / "language"
    language_dir.mkdir()
    phrases = language["paraphrases"]["train"]
    WordTokenizer.fit(phrases, **language["tokenizer"]).save(language_dir / "tokenizer.json")
    (language_dir / "config.yaml").write_text(
        yaml.safe_dump({"config": language}), encoding="utf-8"
    )

    up, keep, down = Instruction.SPEED_UP, Instruction.KEEP_LANE, Instruction.SLOW_DOWN
    speeds = {100: [25, 24, 27], 101: [23, 27 if issue == "ineligible" else 26, 25]}
    labels = {100: [up, keep, up], 101: [up, up, down]}
    for partition, episode_ids in split.items():
        for ep in episode_ids:
            ego = np.zeros((5, 6), dtype=np.float32)
            ego[1:4, 3] = speeds.get(ep, [25, 25, 25])
            np.savez(
                supplement_dir / f"episode_{ep:06d}.npz",
                t=np.arange(5) * 0.2,
                ego=ego,
                neighbors=np.zeros((5, 1, 5), dtype=np.float32),
                neighbor_mask=np.zeros((5, 1), dtype=bool),
            )
        partition_labels = [label for ep in episode_ids for label in labels.get(ep, [up] * 3)]
        np.savez(
            language_dir / f"{partition}.npz",
            episode_id=np.repeat(episode_ids, 3),
            t=np.tile([1, 2, 3], len(episode_ids)),
            instruction=partition_labels,
            text=[phrases[label][0] for label in partition_labels],
        )
    return original, original_dir, supplement_dir, config, run


def test_load_supplement_keeps_only_in_band_speedup_windows_from_train(supplement_inputs):
    data, indices, details = finetune.load_supplement(*supplement_inputs)
    assert data.normalizer is supplement_inputs[0].normalizer
    assert data.windows.episode_ids_set == {100, 101}
    assert indices.tolist() == [0, 4]
    assert details["train_episodes"] == [100, 101]
    assert details["eligible_windows"] == 2


@pytest.mark.parametrize(
    ("supplement_inputs", "message"),
    [
        ("overlap", "original episode IDs overlap"),
        ("tokenizer", "match the EXP-24 oracle and vocabulary"),
        ("oracle", "match the EXP-24 oracle and vocabulary"),
        ("ineligible", "each supplemental training episode"),
    ],
    indirect=["supplement_inputs"],
)
def test_load_supplement_rejects_incompatible_data(supplement_inputs, message):
    with pytest.raises(ValueError, match=f"(?i){message}"):
        finetune.load_supplement(*supplement_inputs)


def test_fit_arm_keeps_update_budget_and_class_sampling_mass(monkeypatch, tmp_path):
    class LabeledData:
        def __init__(self, labels):
            self.labels = np.array(labels)
            self.epochs = []

        def __len__(self):
            return len(self.labels)

        def set_epoch(self, epoch):
            self.epochs.append(epoch)

    stay = INSTRUCTIONS.index(Instruction.KEEP_LANE)
    up = INSTRUCTIONS.index(Instruction.SPEED_UP)
    original = LabeledData([stay, stay, stay, stay, up])
    supplement = LabeledData([up, stay, up])
    train = {"weight_decay": 0.01, "betas": [0.9, 0.999], "eps": 1e-8}
    run = {"seed": 3, "language": {"class_sampling_power": 0.5}, "train": train}
    git = {"commit": "abc123", "dirty": False}
    monkeypatch.setattr(
        finetune,
        "load_checkpoint",
        lambda path: (torch.nn.Linear(1, 1), {"run_config": run, "git": git}),
    )
    monkeypatch.setattr(finetune, "set_seed", lambda _: None)
    monkeypatch.setattr(finetune, "git_provenance", lambda repo: git)
    settings = {"samples_per_epoch": 8, "batch_size": 2, "epochs": 2, "learning_rate": 0.0001}
    calls = []

    def inspect_epoch(model, loader, optimizer):
        assert loader.sampler.replacement
        assert loader.sampler.generator.initial_seed() == run["seed"]
        assert loader.sampler.num_samples == settings["samples_per_epoch"]
        assert loader.batch_size == settings["batch_size"]
        assert len(loader) == 4
        assert optimizer.param_groups[0]["lr"] == settings["learning_rate"]
        calls.append(loader.sampler.weights.numpy().copy())
        return 0.0

    monkeypatch.setattr(finetune, "_train_epoch", inspect_epoch)
    initial = tmp_path / "initial.pt"
    finetune.fit_arm(
        initial, original, tmp_path / "A", settings, supplement, np.array([], dtype=int)
    )
    finetune.fit_arm(initial, original, tmp_path / "B", settings, supplement, np.array([0, 2]))

    assert original.epochs == supplement.epochs == [1, 2, 1, 2]
    assert len(calls) == 4
    for weights in calls[:2]:
        np.testing.assert_allclose(weights, [0.5] * 4 + [1.0])
    for weights in calls[2:]:
        np.testing.assert_allclose(weights, [0.5] * 4 + [1 / 3] * 3)
    for arm in ("A", "B"):
        recorded = json.loads((tmp_path / arm / "training.json").read_text(encoding="utf-8"))
        assert recorded["updates"] == 8
        assert (tmp_path / arm / "final.pt").is_file()
