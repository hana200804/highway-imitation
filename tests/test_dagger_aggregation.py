import json
from pathlib import Path

import numpy as np
import pytest

from hwil.dagger import load_dagger_datasets, make_dagger_dataloaders
from hwil.dataset import WindowDataset, build_window, compute_file_sha256
from hwil.split import save_split
from hwil.train import load_training_config


def _episode(frames, valid=None):
    ego = np.zeros((frames, 6), dtype=np.float32)
    ego[:, 0] = 100 + np.arange(frames) * 5
    ego[:, 1] = 8
    ego[:, 2] = np.pi / 2
    arrays = {
        "t": np.arange(frames, dtype=np.float64) * 0.2,
        "ego": ego,
        "neighbors": np.zeros((frames, 2, 5), dtype=np.float32),
        "neighbor_mask": np.zeros((frames, 2), dtype=np.bool_),
    }
    if valid is not None:
        cloned_future = np.repeat(ego[:, None], 2, axis=1)
        cloned_future[:, :, 1] += np.array([2, 4])
        arrays["expert_future"] = cloned_future
        arrays["expert_future_valid"] = np.array(valid, dtype=np.bool_)
    return arrays


def _save_version(root, version, episodes, **metadata):
    directory = root / "datasets" / version
    directory.mkdir(parents=True)
    entries = []
    for seed, episode in episodes.items():
        name = f"episode_{seed:06d}"
        filename = f"{name}.npz"
        np.savez(directory / filename, **episode)
        entries.append({"episode_id": name, "seed": seed, "file": filename})
    (directory / "metadata.json").write_text(
        json.dumps({"version": version, "episodes": entries, **metadata}), encoding="utf-8"
    )
    return directory


@pytest.fixture
def splits(tmp_path):
    seq = {"prediction_steps": 2, "dt": 0.2}
    base = _save_version(tmp_path, "v1", {seed: _episode(5) for seed in (1, 2, 3)})
    split_path = save_split({"train": [1], "val": [2], "test": [3]}, base / "splits" / "split.json")
    first = _save_version(
        tmp_path,
        "v1-dagger1",
        {1000: _episode(3, [True, True, False])},
        iteration=1,
        parent_version="v1",
        sequence=seq,
    )
    second = _save_version(
        tmp_path,
        "v1-dagger2",
        {1001: _episode(2, [True, True]), 1002: _episode(1, [True])},
        iteration=2,
        parent_version="v1-dagger1",
        sequence=seq,
    )
    config = load_training_config(
        Path(__file__).resolve().parents[1] / "configs" / "dagger.yaml",
        {"sequence": {"history_frames": 2, **seq}, "data": {"neighbors": 2}},
    )
    return config, split_path, first, second


def test_aggregate_uses_cloned_future_and_preserves_v1_holdouts(tmp_path, splits):
    config, split_path, _, _ = splits
    datasets = load_dagger_datasets(config, iteration=2, data_root=tmp_path)
    train = datasets["train"]
    np.testing.assert_array_equal(train.raw_windows.episode_id, [1, 1, 1000, 1001])
    np.testing.assert_array_equal(train.raw_windows.t, [1, 2, 1, 1])
    target = np.array([[2.0, 0.0], [4.0, 0.0]], dtype=np.float32)
    for index in (2, 3):
        np.testing.assert_allclose(train.get_unnormalized(index)["target"], target, atol=1e-6)

    # These windows include the last live state when it has a valid separately cloned target.
    example = build_window(_episode(2, [True, True]), 1, history_frames=2, prediction_steps=2)
    np.testing.assert_allclose(example["target"], target, atol=1e-6)
    assert example["meta"]["timestamp"] == 0.2
    with pytest.raises(ValueError, match="No valid expert future"):
        build_window(_episode(2, [True, False]), 1, history_frames=2, prediction_steps=2)

    for name, ident in (("val", 2), ("test", 3)):
        reference = WindowDataset.from_split(
            split_path.parents[1], [ident], history_frames=2, prediction_steps=2, max_neighbors=2
        )
        original, retained = reference.raw_windows, datasets[name].raw_windows
        for field in ("ego_hist", "nbr_hist", "nbr_mask", "target", "episode_id", "t", "timestamp"):
            np.testing.assert_array_equal(getattr(retained, field), getattr(original, field))
        assert datasets[name].normalizer is train.normalizer

    assert train.normalizer.data_version == "v1-dagger2"
    assert train.normalizer.split_file_sha256 == compute_file_sha256(split_path)
    np.testing.assert_allclose(
        train.normalizer.target_mean, train.raw_windows.target.mean(axis=(0, 1)), atol=1e-6
    )

    loaders = make_dagger_dataloaders(config, iteration=2, data_root=tmp_path)
    assert loaders["train"].batch_size == config["train"]["batch_size"]
    assert set(next(iter(loaders["train"]))["meta"]["episode_id"].tolist()) == {1, 1000, 1001}
    assert loaders["val"].dataset.episode_ids_set == {2}
    assert loaders["test"].dataset.episode_ids_set == {3}


def test_aggregation_fails_when_dagger_labels_are_missing(tmp_path, splits):
    config, _, first, _ = splits
    np.savez(first / "episode_001000.npz", **_episode(5))
    with pytest.raises(ValueError, match="missing expert labels"):
        load_dagger_datasets(config, iteration=1, data_root=tmp_path)


def test_aggregation_rejects_seeds_reused_across_iterations(tmp_path, splits):
    config, _, _, second = splits
    path = second / "metadata.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata["episodes"][0]["seed"] = 1000
    path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="overlap an earlier dataset"):
        load_dagger_datasets(config, iteration=2, data_root=tmp_path)
