import json

import numpy as np
import pytest

import hwil.data as data
from hwil.config import load_config
from hwil.data import EVAL_SEED_START, collect_dataset, collect_episode, collection_seeds
from scripts.inspect_env import BASE_CONFIG


@pytest.fixture
def tiny_config():
    return load_config(
        BASE_CONFIG,
        overrides={
            "env": {"config": {"duration": 0.6, "vehicles_count": 2}},
            "data": {"neighbors": 3},
        },
    )


@pytest.mark.smoke
def test_episode_schema(tiny_config):
    schema = {
        "t": ((3,), np.float64),
        "step": ((3,), np.int32),
        "ego": ((3, 6), np.float32),
        "ego_lane_index": ((3,), np.int32),
        "expert_action": ((3, 2), np.float32),
        "neighbors": ((3, 3, 5), np.float32),
        "neighbor_mask": ((3, 3), np.bool_),
        "crashed": ((3,), np.bool_),
        "terminated": ((3,), np.bool_),
        "truncated": ((3,), np.bool_),
        "off_road": ((3,), np.bool_),
    }
    for seed in range(2):
        episode = collect_episode(tiny_config, seed).arrays
        assert episode.keys() == schema.keys()
        for key, (shape, dtype) in schema.items():
            assert episode[key].shape == shape
            assert episode[key].dtype == dtype
        np.testing.assert_allclose(episode["t"], [0.2, 0.4, 0.6])
        np.testing.assert_array_equal(episode["step"], [1, 2, 3])
        np.testing.assert_array_equal(episode["truncated"], [False, False, True])
        assert not episode["crashed"].any()
        assert not episode["terminated"].any()
        assert not episode["off_road"].any()
        assert episode["neighbor_mask"][:, :2].all()
        assert not episode["neighbor_mask"][:, 2].any()
        assert not episode["neighbors"][:, 2].any()
        distances = np.linalg.norm(
            episode["neighbors"][:, :2, :2] - episode["ego"][:, None, :2], axis=2
        )
        assert (distances[:, 0] <= distances[:, 1]).all()


@pytest.mark.smoke
def test_episode_is_deterministic(tiny_config):
    first = collect_episode(tiny_config, seed=1).arrays
    second = collect_episode(tiny_config, seed=1).arrays
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])


@pytest.mark.smoke
def test_episode_ends_at_exact_policy_horizon(tiny_config):
    tiny_config["env"]["config"].update(duration=30, vehicles_count=0)
    episode = collect_episode(tiny_config, seed=0).arrays
    assert len(episode["t"]) == 150
    assert episode["t"][-1] == 30
    assert episode["truncated"][-1]
    assert not episode["truncated"][:-1].any()


def test_collection_seeds_reject_eval_overlap():
    assert list(collection_seeds(EVAL_SEED_START - 1, 1)) == [EVAL_SEED_START - 1]
    with pytest.raises(ValueError, match="overlap the evaluation range"):
        collection_seeds(EVAL_SEED_START - 1, 2)


def test_dataset_keeps_valid_episode_and_logs_crash(tmp_path, monkeypatch, tiny_config):
    tiny_config["data"].update(version="v1", seed_start=0, episodes=2, min_frames=3, workers=1)

    def collect_with_crash(config, seed):
        episode = collect_episode(config, seed)
        if seed == 1:
            episode.arrays["crashed"][-1] = True
            episode.arrays["terminated"][-1] = True
        return episode

    monkeypatch.setattr(data, "collect_episode", collect_with_crash)
    dataset_dir = collect_dataset(tiny_config, tmp_path, repo_dir=BASE_CONFIG.parents[1])
    metadata = json.loads((dataset_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["version"] == "v1"
    assert metadata["seed_range"] == {"start": 0, "stop_exclusive": 2}
    assert metadata["counts"] == {
        "collected": 2,
        "kept": 1,
        "dropped": 1,
        "dropped_by_reason": {"crashed": 1},
    }
    assert metadata["stats"]["frames"] == 3
    kept, dropped = metadata["episodes"]
    assert kept["drop_reason"] is None
    assert kept["env_config"]["config"]["duration"] == 0.6
    assert dropped["seed"] == 1
    assert dropped["crashed"]
    assert dropped["drop_reason"] == "crashed"
    assert dropped["file"] is None
    assert list(dataset_dir.glob("*.npz")) == [dataset_dir / kept["file"]]
    with np.load(dataset_dir / kept["file"], allow_pickle=False) as saved:
        expected = collect_episode(tiny_config, seed=0).arrays
        for key in expected:
            np.testing.assert_array_equal(saved[key], expected[key])


def test_collect_dataset_applies_episode_filter_only_after_standard_checks(tmp_path, monkeypatch):
    config = {
        "data": {
            "version": "filtered",
            "seed_start": 10,
            "episodes": 3,
            "min_frames": 2,
            "workers": 1,
        }
    }
    ego = np.zeros((2, 6), dtype=np.float32)

    def collect_synthetic_episode(config, seed):
        rows = ego.copy()
        rows[:, 3] = seed
        return data.Episode(
            {
                "t": np.array([0.2, 0.4]),
                "ego": rows,
                "ego_lane_index": np.array([0, 0]),
                "expert_action": np.zeros((2, 2)),
                "neighbors": np.zeros((2, 1, 5)),
                "crashed": np.array([False, seed == 12]),
                "off_road": np.array([False, False]),
            },
            env_config={},
        )

    filtered_speeds = []

    def reject(arrays):
        speed = arrays["ego"][0, 3]
        filtered_speeds.append(speed)
        return "no_speedup_window_in_band" if speed == 11 else None

    monkeypatch.setattr(data, "collect_episode", collect_synthetic_episode)
    monkeypatch.setattr(data, "git_provenance", lambda repo: {"commit": "abc123", "dirty": False})
    dataset = collect_dataset(config, tmp_path, repo_dir=tmp_path, episode_filter=reject)
    metadata = json.loads((dataset / "metadata.json").read_text(encoding="utf-8"))
    assert filtered_speeds == [10, 11]
    assert metadata["counts"] == {
        "collected": 3,
        "kept": 1,
        "dropped": 2,
        "dropped_by_reason": {"no_speedup_window_in_band": 1, "crashed": 1},
    }
    assert [episode["drop_reason"] for episode in metadata["episodes"]] == [
        None,
        "no_speedup_window_in_band",
        "crashed",
    ]
    assert [path.name for path in dataset.glob("*.npz")] == ["episode_000010.npz"]
