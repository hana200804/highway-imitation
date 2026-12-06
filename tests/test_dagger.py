from copy import deepcopy
from random import Random

import gymnasium as gym
import numpy as np
import pytest
from highway_env.envs.highway_env import HighwayEnv
from highway_env.vehicle.kinematics import Vehicle

from hwil.dagger import beta_schedule, clone_environment, expert_label, expert_relabel, mixed_action
from hwil.data import install_idm_ego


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
