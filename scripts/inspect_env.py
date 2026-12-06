"""Inspect the installed HighwayEnv API and run its built-in driving expert."""

from importlib.metadata import version
from pathlib import Path
from pprint import pprint

import gymnasium as gym
import torch
from highway_env.envs.common.abstract import AbstractEnv
from highway_env.envs.common.action import action_factory
from highway_env.vehicle.behavior import IDMVehicle

from hwil.config import load_config

BASE_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "base.yaml"


def install_idm_ego(env: AbstractEnv) -> IDMVehicle:
    """Replace the single ego vehicle after reset, preserving its spawn state."""
    original = env.vehicle
    expert = IDMVehicle.create_from(original)
    # The environment reads the ego, while Road.act advances vehicles on the road.
    env.road.vehicles[env.road.vehicles.index(original)] = expert
    env.vehicle = expert
    return expert


def main() -> None:
    for package in ("gymnasium", "highway-env", "torch"):
        print(f"{package}=={version(package)}")
    print(f"Torch CUDA version: {torch.version.cuda}")

    registered = sorted(
        spec.id
        for spec in gym.registry.values()
        if str(spec.entry_point).startswith("highway_env.")
    )
    print(f"Registered environment IDs ({len(registered)}):")
    pprint(registered)

    config = load_config(BASE_CONFIG)
    env_config = config["env"]
    with gym.make(env_config["id"], config=env_config["config"]) as wrapped:
        env = wrapped.unwrapped
        defaults = env.default_config()
        print(f"Default config for {env_config['id']}:")
        pprint(defaults)

        observation, _ = wrapped.reset(seed=config["seed"])
        print(f"Base observation space: {wrapped.observation_space}")
        print(f"Reset observation shape: {observation.shape}")
        print(f"Kinematics features: {env.observation_type.features}")

        print("Action types and example spaces:")
        for action_config in (
            {"type": "ContinuousAction"},
            {"type": "DiscreteAction"},
            {"type": "DiscreteMetaAction"},
            {"type": "MultiAgentAction", "action_config": {"type": "DiscreteMetaAction"}},
        ):
            print(f"  {action_config['type']}: {action_factory(env, action_config).space()}")
        print(f"Base meta-actions: {env.action_type.actions}")
        print(f"Available at reset: {env.action_type.get_available_actions()}")

        sim_hz = env.config["simulation_frequency"]
        policy_hz = env.config["policy_frequency"]
        print(
            f"Default frequencies: {defaults['simulation_frequency']} Hz simulation, "
            f"{defaults['policy_frequency']} Hz policy"
        )
        print(f"Base frequencies: {sim_hz} Hz simulation, {policy_hz} Hz policy")
        print(f"Base time steps: physics={1 / sim_hz:.8f} s, frames={1 / policy_hz:g} s")

        idle = env.action_type.actions_indexes["IDLE"]
        print(f"Original ego: {type(env.vehicle).__name__}")
        expert = install_idm_ego(env)
        print(
            f"Expert ego: {type(expert).__name__}, MOBIL enabled={expert.enable_lane_change}, "
            f"initial lane_index={expert.lane_index}"
        )
        print(f"Expert rollout: seed={config['seed']}, action={idle} (IDLE)")
        for step in range(1, 21):
            _, _, terminated, truncated, _ = wrapped.step(idle)
            ego = env.vehicle
            x, y = ego.position
            print(
                f"step={step:02d} t={env.time:.2f}s position=({x:.3f}, {y:.3f})m "
                f"heading={ego.heading:.4f}rad speed={ego.speed:.3f}m/s "
                f"lane_index={ego.lane_index} terminated={terminated} truncated={truncated}"
            )
            if terminated or truncated:
                break


if __name__ == "__main__":
    main()
