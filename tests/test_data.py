import numpy as np
import pytest

from hwil.config import load_config
from hwil.data import EVAL_SEED_START, collect_episode, collection_seeds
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


def test_collection_seeds_reject_eval_overlap():
    assert list(collection_seeds(EVAL_SEED_START - 1, 1)) == [EVAL_SEED_START - 1]
    with pytest.raises(ValueError, match="overlap the evaluation range"):
        collection_seeds(EVAL_SEED_START - 1, 2)
