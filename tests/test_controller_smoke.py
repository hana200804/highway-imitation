import math
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from highway_env.envs.common.action import ContinuousAction

from hwil.controller import PurePursuitController, load_controller_config, to_env_action
from hwil.safety import SafetyLayer, SafetyReason

CONTROLLER_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "controller.yaml"


@pytest.mark.smoke
def test_closed_loop_keep_lane_smoke():
    cfg = load_controller_config(CONTROLLER_CONFIG_PATH)
    env_cfg = {**cfg["env"]["config"], "ego_spacing": 4.0, "initial_lane_id": 1}
    controller = PurePursuitController.from_config(cfg)
    safety = SafetyLayer.from_config(cfg)
    dt = cfg["sequence"]["dt"]
    steps = np.arange(1, cfg["sequence"]["prediction_steps"] + 1)

    with gym.make(cfg["env"]["id"], config=env_cfg) as wrapped:
        wrapped.reset(seed=cfg["seed"])
        env = wrapped.unwrapped
        assert isinstance(env.action_type, ContinuousAction)
        ego = env.vehicle
        lane = env.road.network.get_lane(ego.lane_index)
        # Offset the initial pose so the steering loop has to recenter the car.
        ego.position[1] += 1.0

        for step in range(50):
            s, _ = lane.local_coordinates(ego.position)
            positions = np.array([lane.position(s + i * ego.speed * dt, 0.0) for i in steps])
            cos_h, sin_h = math.cos(ego.heading), math.sin(ego.heading)
            waypoints = (positions - ego.position) @ np.array([[cos_h, -sin_h], [sin_h, cos_h]])

            obs_timestamp = step * dt
            decision = safety.check(waypoints, obs_timestamp, obs_timestamp + 0.01, ego.speed)
            cmd = controller.step(waypoints, ego.speed) if decision.accepted else decision.fallback
            action = to_env_action(*cmd, env.action_type)
            assert wrapped.action_space.contains(action)

            _, _, terminated, truncated, _ = wrapped.step(action)
            assert not terminated and not truncated
            assert ego.on_road and not ego.crashed

            _, lateral_offset = lane.local_coordinates(ego.position)
            assert abs(lateral_offset) <= 1.0
            if step >= 10:
                assert abs(lateral_offset) < 0.05

    assert safety.counts[SafetyReason.OK] == safety.total_checks == 50
    assert safety.rejected_checks == 0
