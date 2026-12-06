import json
from copy import deepcopy
from pathlib import Path
from random import Random

import gymnasium as gym
import numpy as np
import pytest
from highway_env.envs.highway_env import HighwayEnv
from highway_env.vehicle.kinematics import Vehicle

from hwil.config import load_config
from hwil.dagger import (
    DaggerRecorder,
    beta_schedule,
    clone_environment,
    expert_label,
    expert_relabel,
    iteration_seeds,
    mixed_action,
)
from hwil.data import EVAL_SEED_START, collect_episode, install_idm_ego
from hwil.dataset import load_dataset_metadata, load_episode_npz


def make_highway(action_type="DiscreteMetaAction", duration=3):
    return gym.make(
        "highway-v0",
        config={
            "action": {"type": action_type},
            "duration": duration,
            "lanes_count": 3,
            "vehicles_count": 5,
            "simulation_frequency": 15,
            "policy_frequency": 5,
        },
    )


def test_clone_keeps_independent_road_vehicles_and_rng():
    with make_highway("ContinuousAction") as wrapped:
        env = wrapped.unwrapped
        assert isinstance(env, HighwayEnv)
        wrapped.reset(seed=17)
        action = np.array([0.3, 0], dtype=np.float32)
        wrapped.step(action)
        clone = clone_environment(wrapped)
        assert clone is not env
        assert clone.road is not env.road
        assert clone.road.network is not env.road.network
        assert clone.np_random is not env.np_random
        assert clone.road.np_random is clone.np_random
        assert clone.action_type.env is clone
        assert clone.observation_type.env is clone
        assert clone.vehicle in clone.road.vehicles
        for original, copied in zip(env.road.vehicles, clone.road.vehicles, strict=True):
            assert copied is not original
            assert copied.road is clone.road
            assert not np.shares_memory(original.position, copied.position)

        rng_state = deepcopy(env.np_random.bit_generator.state)
        assert clone.np_random.bit_generator.state == rng_state
        clone.road.np_random.random()
        old_positions = np.stack([vehicle.position for vehicle in env.road.vehicles])
        old_steps, old_time = env.steps, env.time
        install_idm_ego(clone)
        clone.step(None)
        assert clone.steps == old_steps + 3
        assert clone.time > old_time
        assert (env.steps, env.time) == (old_steps, old_time)
        assert env.np_random.bit_generator.state == rng_state
        np.testing.assert_array_equal(
            [vehicle.position for vehicle in env.road.vehicles], old_positions
        )


@pytest.mark.parametrize("action_type", ["DiscreteMetaAction", "ContinuousAction"])
def test_expert_relabel_matches_actual_expert_rollout(action_type):
    with (
        make_highway(action_type, duration=1) as live,
        make_highway(action_type, duration=5) as ref,
    ):
        live.reset(seed=2)
        ref.reset(seed=2)
        if action_type == "ContinuousAction":
            assert type(live.unwrapped.vehicle) is Vehicle
        original = live.unwrapped.vehicle
        labelled = expert_label(live)
        assert labelled.valid
        assert labelled.future.shape == (10, 6)
        assert labelled.future.dtype == np.float32
        assert live.unwrapped.vehicle is original
        assert live.unwrapped.steps == 0
        np.testing.assert_array_equal(expert_relabel(live), labelled.future)

        expert = install_idm_ego(ref.unwrapped)
        expert.act()
        expert.clip_actions()
        np.testing.assert_allclose(
            labelled.action, [expert.action["acceleration"], expert.action["steering"]]
        )
        # Start the reference rollout afresh because act() may update the lane target.
        ref.reset(seed=2)
        expert = install_idm_ego(ref.unwrapped)
        idle = (
            ref.unwrapped.action_type.actions_indexes["IDLE"]
            if (action_type == "DiscreteMetaAction")
            else None
        )
        expected = []
        for _ in range(10):
            ref.step(idle)
            expected.append((*expert.position, expert.heading, expert.speed, *expert.velocity))
        np.testing.assert_array_equal(labelled.future, np.asarray(expected, dtype=np.float32))


def test_beta_schedule_and_mixing():
    assert [beta_schedule(i, 1.0, 0.5) for i in range(4)] == [1, 0.5, 0.25, 0.125]
    assert beta_schedule(2, 0.8, 0.25) == pytest.approx(0.05)
    for invalid in [(-1, 1, 0.5), (1, 1.1, 0.5), (1, 1, float("nan"))]:
        with pytest.raises(ValueError):
            beta_schedule(*invalid)

    first, second = Random(8), Random(8)
    actual = [mixed_action("expert", "learner", 0.4, first) for _ in range(20)]
    expected = ["expert" if second.random() < 0.4 else "learner" for _ in range(20)]
    assert actual == expected
    assert set(actual) == {"expert", "learner"}
    assert mixed_action("expert", "learner", 0, first) == "learner"
    assert mixed_action("expert", "learner", 1, first) == "expert"
    with pytest.raises(ValueError, match="beta"):
        mixed_action("expert", "learner", 2, first)


def test_relabelling_flags_a_clone_collision_without_mutating_live_ego():
    with make_highway("ContinuousAction") as wrapped:
        wrapped.reset(seed=17)
        ego = wrapped.unwrapped.vehicle
        ego.impact = np.zeros(2)
        label = expert_label(wrapped)
        assert not label.valid
        assert label.future.shape == (10, 6)
        assert not ego.crashed
        np.testing.assert_array_equal(ego.impact, [0, 0])


@pytest.fixture
def data_root(tmp_path):
    dataset = tmp_path / "datasets" / "v1"
    dataset.mkdir(parents=True)
    original_episodes = [{"seed": 10, "file": "episode_000010.npz"}, {"seed": 11, "file": None}]
    (dataset / "metadata.json").write_text(
        json.dumps({"version": "v1", "episodes": original_episodes}), encoding="utf-8"
    )
    return tmp_path


def test_recorder_schema_and_crash_frame(data_root, caplog):
    recorder = DaggerRecorder(
        data_root, iteration=1, beta=0.5, policy_checkpoint="best.pt", seeds=[1_000], neighbors=3
    )
    with make_highway("ContinuousAction") as wrapped:
        wrapped.reset(seed=10)
        with pytest.raises(ValueError, match="reset seed"):
            recorder.start_episode(1_000, wrapped)
        wrapped.reset(seed=1_000)
        recorder.start_episode(1_000, wrapped)
        label = recorder.record_frame()
        assert label is not None and label.valid
        with pytest.raises(ValueError, match="consecutive"):
            recorder.record_frame()
        # Force the next live step to consume a pending impact and terminate.
        wrapped.unwrapped.vehicle.impact = np.zeros(2)
        _, _, terminated, truncated, _ = wrapped.step(np.zeros(2, dtype=np.float32))
        assert terminated and wrapped.unwrapped.vehicle.crashed
        assert recorder.record_frame(terminated=terminated, truncated=truncated) is None
        with pytest.raises(RuntimeError, match="terminal"):
            recorder.record_frame()
        recorder.end_episode()

    path = recorder.save()
    arrays = load_episode_npz(path / "episode_001000.npz")
    base = Path(__file__).resolve().parents[1] / "configs" / "base.yaml"
    config = load_config(
        base,
        {"env": {"config": {"duration": 0.4, "vehicles_count": 5}}, "data": {"neighbors": 3}},
    )
    v1_arrays = collect_episode(config, seed=1_000).arrays
    assert arrays.keys() == v1_arrays.keys() | {"expert_future", "expert_future_valid"}
    for key, values in v1_arrays.items():
        assert arrays[key].dtype == values.dtype
        assert arrays[key].shape == values.shape
    np.testing.assert_allclose(arrays["t"], [0, 0.2])
    np.testing.assert_array_equal(arrays["crashed"], [False, True])
    np.testing.assert_array_equal(arrays["expert_future_valid"], [True, False])
    assert arrays["expert_future"].shape == (2, 10, 6)
    np.testing.assert_array_equal(arrays["expert_future"][0], label.future)
    np.testing.assert_array_equal(arrays["expert_action"][0], label.action)

    metadata = load_dataset_metadata(path)
    assert metadata["version"] == "v1-dagger1"
    assert metadata["parent_version"] == "v1" and metadata["iteration"] == 1
    assert Path(metadata["policy_checkpoint"]) == Path("best.pt").resolve()
    assert metadata["beta"] == 0.5 and metadata["seeds"] == [1_000]
    assert metadata["git"]["commit"]
    assert metadata["counts"]["dropped"] == 0 and metadata["counts"]["crash_episodes"] == 1
    assert metadata["episodes"][0]["crashed"] and "Keeping DAgger crash" in caplog.text
    with pytest.raises(FileExistsError):
        recorder.save()


def test_seed_reservations(data_root):
    assert list(iteration_seeds(1, 1_000, 2)) == [1_000, 1_001]
    assert list(iteration_seeds(3, 1_000, 2)) == [1_004, 1_005]
    assert list(iteration_seeds(1, EVAL_SEED_START - 1, 1)) == [EVAL_SEED_START - 1]
    with pytest.raises(ValueError, match="evaluation"):
        iteration_seeds(2, EVAL_SEED_START - 1, 1)
    for seeds, reason in [
        ([10], "overlap"),
        ([11], "overlap"),
        ([1000, 1000], "unique"),
        ([EVAL_SEED_START], "evaluation"),
        ([-1], "nonnegative"),
        ([1.2], "integers"),
    ]:
        with pytest.raises(ValueError, match=reason):
            DaggerRecorder(
                data_root, iteration=1, beta=0.5, policy_checkpoint="best.pt", seeds=seeds
            )


def test_sparse_relabelling_keeps_each_frame_and_expert_command(data_root):
    recorder = DaggerRecorder(
        data_root,
        iteration=1,
        beta=0.5,
        policy_checkpoint="best.pt",
        seeds=[1_000],
        relabel_every=2,
    )
    with make_highway("ContinuousAction") as wrapped:
        wrapped.reset(seed=1_000)
        recorder.start_episode(1_000, wrapped)
        for frame in range(3):
            exact = expert_label(wrapped, optimize=False)
            actual = recorder.record_frame()
            assert actual is not None
            np.testing.assert_array_equal(actual.action, exact.action)
            if frame % 2 == 0:
                assert actual.valid == exact.valid
                np.testing.assert_array_equal(actual.future, exact.future)
            else:
                assert not actual.valid
                assert not actual.future.any()
            if frame < 2:
                wrapped.step(np.zeros(2, dtype=np.float32))
        recorder.end_episode()
    directory = recorder.save()
    episode = load_episode_npz(directory / "episode_001000.npz")
    np.testing.assert_array_equal(episode["step"], [1, 2, 3])
    np.testing.assert_array_equal(episode["expert_future_valid"], [True, False, True])
    assert load_dataset_metadata(directory)["relabel_every"] == 2
