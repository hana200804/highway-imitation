"""Collect policy-rate expert rollouts from HighwayEnv."""

from dataclasses import dataclass
from math import dist, isclose

import gymnasium as gym
import numpy as np
from highway_env.envs.common.abstract import AbstractEnv
from highway_env.vehicle.behavior import IDMVehicle

from hwil.config import Config

EVAL_SEED_START = 100_000


@dataclass
class Episode:
    arrays: dict[str, np.ndarray]
    env_config: Config


def collection_seeds(start: int, count: int) -> range:
    """Reserve every seed at or above EVAL_SEED_START for closed-loop evaluation."""
    if start < 0 or count < 1:
        raise ValueError("Collection requires nonnegative seeds and a positive episode count")
    if start + count > EVAL_SEED_START:
        raise ValueError(f"Collection seeds overlap the evaluation range [{EVAL_SEED_START}, ∞)")
    return range(start, start + count)


def install_idm_ego(env: AbstractEnv) -> IDMVehicle:
    """Replace the single ego vehicle after reset, preserving its spawn state."""
    original = env.vehicle
    expert = IDMVehicle.create_from(original)
    # The environment reads the ego, while Road.act advances vehicles on the road.
    env.road.vehicles[env.road.vehicles.index(original)] = expert
    env.vehicle = expert
    return expert


def collect_episode(config: Config, seed: int) -> Episode:
    """Record world-frame states and the last applied action of each policy step."""
    collection_seeds(seed, 1)
    env_settings = config["env"]
    neighbor_count = config["data"]["neighbors"]
    if neighbor_count < 1:
        raise ValueError("Collection requires a positive neighbor count")
    timestamps, ego_rows, lanes, actions = [], [], [], []
    neighbor_rows, masks, flags = [], [], []

    with gym.make(env_settings["id"], config=env_settings["config"]) as wrapped:
        env = wrapped.unwrapped
        sim_hz = env.config["simulation_frequency"]
        policy_hz = env.config["policy_frequency"]
        if (
            policy_hz <= 0
            or sim_hz <= 0
            or sim_hz % policy_hz
            or not isclose(config["sequence"]["dt"], 1 / policy_hz)
        ):
            raise ValueError("The simulation and policy frequencies must agree with sequence.dt")
        if env.config["controlled_vehicles"] != 1:
            raise ValueError("Collection requires a single ego vehicle")
        wrapped.reset(seed=seed)
        expert = install_idm_ego(env)
        idle = env.action_type.actions_indexes["IDLE"]

        while True:
            _, _, terminated, truncated, _ = wrapped.step(idle)
            timestamps.append(env.steps / sim_hz)
            ego_rows.append((*expert.position, expert.heading, expert.speed, *expert.velocity))
            lanes.append(expert.lane_index[2])
            # Vehicle.step consumes this dictionary after clipping the physical command.
            actions.append((expert.action["acceleration"], expert.action["steering"]))

            nearest = sorted(
                (vehicle for vehicle in env.road.vehicles if vehicle is not expert),
                key=lambda vehicle: dist(expert.position, vehicle.position),
            )[:neighbor_count]
            neighbors = np.zeros((neighbor_count, 5), dtype=np.float32)
            for index, vehicle in enumerate(nearest):
                neighbors[index] = (*vehicle.position, vehicle.heading, *vehicle.velocity)
            neighbor_rows.append(neighbors)
            masks.append(np.arange(neighbor_count) < len(nearest))
            flags.append((expert.crashed, terminated, truncated, not expert.on_road))
            if terminated or truncated or expert.crashed:
                break

    crashed, terminated, truncated, off_road = np.asarray(flags, dtype=np.bool_).T
    return Episode(
        arrays={
            "t": np.asarray(timestamps, dtype=np.float64),
            "step": np.arange(1, len(timestamps) + 1, dtype=np.int32),
            "ego": np.asarray(ego_rows, dtype=np.float32),
            "ego_lane_index": np.asarray(lanes, dtype=np.int32),
            "expert_action": np.asarray(actions, dtype=np.float32),
            "neighbors": np.stack(neighbor_rows),
            "neighbor_mask": np.stack(masks),
            "crashed": crashed,
            "terminated": terminated,
            "truncated": truncated,
            "off_road": off_road,
        },
        env_config={"id": env_settings["id"], "config": env.config},
    )
