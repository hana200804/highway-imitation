import gymnasium as gym
import numpy as np
import pytest
from highway_env.vehicle.behavior import IDMVehicle

from hwil.config import load_config
from scripts.inspect_env import BASE_CONFIG, install_idm_ego


@pytest.mark.smoke
def test_highway_kinematics_and_expert_rollout():
    config = load_config(BASE_CONFIG)
    env_config = config["env"]["config"]
    obs_config = env_config["observation"]
    expected_shape = (obs_config["vehicles_count"], len(obs_config["features"]))
    dt = config["sequence"]["dt"]

    with gym.make(config["env"]["id"], config=env_config) as wrapped:
        env = wrapped.unwrapped
        obs, _ = wrapped.reset(seed=config["seed"])

        assert obs.shape == wrapped.observation_space.shape == expected_shape
        assert wrapped.observation_space.contains(obs)
        assert env.observation_type.features == obs_config["features"]

        sim_hz = env.config["simulation_frequency"]
        policy_hz = env.config["policy_frequency"]
        assert sim_hz % policy_hz == 0
        assert dt == pytest.approx(1 / policy_hz)

        original = env.vehicle
        idle = env.action_type.actions_indexes["IDLE"]
        expert = install_idm_ego(env)
        start_position = expert.position.copy()
        start_speed = expert.speed
        start_lane = expert.lane_index

        assert isinstance(env.vehicle, IDMVehicle)
        assert expert.enable_lane_change
        assert expert in env.road.vehicles
        assert original not in env.road.vehicles

        for _ in range(20):
            obs, _, terminated, truncated, _ = wrapped.step(idle)
            assert wrapped.observation_space.contains(obs)
            assert not terminated
            assert not truncated
            ego = env.vehicle
            assert ego is expert
            assert np.isfinite([*ego.position, ego.heading, ego.speed]).all()
            assert len(ego.lane_index) == 3

        assert expert.position[0] > start_position[0]
        assert expert.speed != start_speed
        assert expert.lane_index != start_lane
        assert env.steps == 20 * (sim_hz // policy_hz)
        assert env.time == pytest.approx(20 * dt)
