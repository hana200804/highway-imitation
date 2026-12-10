"""Collect policy-rate expert rollouts from HighwayEnv."""

import json
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from math import ceil, dist, isclose, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import gymnasium as gym
import numpy as np
from highway_env.envs.common.abstract import AbstractEnv
from highway_env.vehicle.behavior import IDMVehicle
from highway_env.vehicle.controller import ControlledVehicle

from hwil.config import Config, git_provenance, load_inherited_config
from hwil.pixels import latest_pixel_frame, load_pixel_config

EVAL_SEED_START = 100_000


@dataclass
class Episode:
    arrays: dict[str, np.ndarray]
    env_config: Config


@dataclass(frozen=True)
class WorldFrame:
    """Policy-rate vehicle state in the same format as a recorded episode row."""

    ego: np.ndarray
    neighbors: np.ndarray
    neighbor_mask: np.ndarray


def capture_world_frame(env: AbstractEnv, neighbor_count: int) -> WorldFrame:
    """Read ego and nearest neighbors, ordered by world-frame Euclidean distance."""
    ego = env.vehicle
    nearest = sorted(
        (vehicle for vehicle in env.road.vehicles if vehicle is not ego),
        key=lambda vehicle: dist(ego.position, vehicle.position),
    )[:neighbor_count]
    neighbors = np.zeros((neighbor_count, 5), dtype=np.float32)
    for index, vehicle in enumerate(nearest):
        neighbors[index] = (*vehicle.position, vehicle.heading, *vehicle.velocity)
    return WorldFrame(
        ego=np.asarray((*ego.position, ego.heading, ego.speed, *ego.velocity), dtype=np.float32),
        neighbors=neighbors,
        neighbor_mask=np.arange(neighbor_count) < len(nearest),
    )


def load_data_config(path: str | Path, overrides: Mapping[str, Any] | None = None) -> Config:
    """Resolve the collection settings and any opt-in pixel observation."""
    config = load_inherited_config(path, overrides, relative_fields=("pixel_config",))
    pixel_config = config.pop("pixel_config", None)
    if pixel_config is not None:
        pixels = load_pixel_config(pixel_config)
        observation = pixels["env"]["config"]["observation"]
        if observation["stack_size"] != config["sequence"]["history_frames"]:
            raise ValueError("Observation stack_size must match sequence.history_frames")
        config["env"]["config"]["observation"] = observation
    return config


def collection_seeds(start: int, count: int) -> range:
    """Reserve every seed at or above EVAL_SEED_START for closed-loop evaluation."""
    if start < 0 or count < 1:
        raise ValueError("Collection requires nonnegative seeds and a positive episode count")
    if start + count > EVAL_SEED_START:
        raise ValueError(f"Collection seeds overlap the evaluation range [{EVAL_SEED_START}, ∞)")
    return range(start, start + count)


def install_idm_ego(env: AbstractEnv) -> IDMVehicle:
    """Replace the single ego vehicle while preserving its pose and speed."""
    original = env.vehicle
    if isinstance(original, ControlledVehicle):
        expert = IDMVehicle.create_from(original)
    else:
        # ContinuousAction creates a plain Vehicle with no desired lane or speed.
        expert = IDMVehicle(
            original.road,
            original.position,
            heading=original.heading,
            speed=original.speed,
            target_lane_index=original.lane_index,
            target_speed=original.lane.speed_limit,
        )
    # The environment reads the ego, while Road.act advances vehicles on the road.
    env.road.vehicles[env.road.vehicles.index(original)] = expert
    env.vehicle = expert
    return expert


def expert_speeds(settings: Mapping[str, Any], seed: int) -> tuple[float, float]:
    """Draw an initial speed and keep a fixed IDM target speed above that range."""
    lower, upper = map(float, settings["initial_mps"])
    target = float(settings["target_mps"])
    if not all(map(isfinite, (lower, upper, target))) or not 0 < lower <= upper < target:
        raise ValueError("Expected positive finite initial speeds below the IDM target")
    return float(np.random.default_rng(seed).uniform(lower, upper)), target


def collect_episode(config: Config, seed: int) -> Episode:
    """Record world-frame states and the last applied action of each policy step."""
    collection_seeds(seed, 1)
    env_settings = config["env"]
    neighbor_count = config["data"]["neighbors"]
    if neighbor_count < 1:
        raise ValueError("Collection requires a positive neighbor count")
    timestamps, ego_rows, lanes, actions = [], [], [], []
    neighbor_rows, masks, flags = [], [], []
    pixel_rows = []

    with gym.make(env_settings["id"], config=env_settings["config"]) as wrapped:
        env = wrapped.unwrapped
        record_pixels = env.config["observation"]["type"] == "GrayscaleObservation"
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
        # HighwayEnv accumulates time in floats, which can add a step at exact horizons.
        rollout = gym.wrappers.TimeLimit(
            wrapped, max_episode_steps=ceil(env.config["duration"] * policy_hz)
        )
        rollout.reset(seed=seed)
        expert = install_idm_ego(env)
        if "expert_speed" in config["data"]:
            expert.speed, expert.target_speed = expert_speeds(config["data"]["expert_speed"], seed)
        idle = env.action_type.actions_indexes["IDLE"]

        while True:
            observation, _, terminated, truncated, _ = rollout.step(idle)
            if record_pixels:
                pixel_rows.append(latest_pixel_frame(observation))
            frame = capture_world_frame(env, neighbor_count)
            timestamps.append(env.steps / sim_hz)
            ego_rows.append(frame.ego)
            lanes.append(expert.lane_index[2])
            # Vehicle.step consumes this dictionary after clipping the physical command.
            actions.append((expert.action["acceleration"], expert.action["steering"]))

            neighbor_rows.append(frame.neighbors)
            masks.append(frame.neighbor_mask)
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
            **({"pixels": np.stack(pixel_rows)} if record_pixels else {}),
        },
        env_config={"id": env_settings["id"], "config": env.config},
    )


def _drop_reason(arrays: dict[str, np.ndarray], min_frames: int) -> str | None:
    if arrays["crashed"].any():
        return "crashed"
    if arrays["off_road"].any():
        return "off_road"
    if len(arrays["t"]) < min_frames:
        return "too_short"
    if not all(
        np.isfinite(arrays[key]).all() for key in ("t", "ego", "expert_action", "neighbors")
    ):
        return "nonfinite"
    return None


def _collect_rollouts(config: Config, seeds: range) -> Iterator[Episode]:
    collect = partial(collect_episode, config)
    workers = config["data"]["workers"]
    if workers == 1:
        yield from map(collect, seeds)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        yield from pool.map(collect, seeds)


def _summarize(speeds: list[np.ndarray], actions: list[np.ndarray], lane_changes: int) -> Config:
    if not speeds:
        return {
            "frames": 0,
            "speed_mean_mps": None,
            "speed_std_mps": None,
            "lane_changes": 0,
            "acceleration_range_mps2": None,
            "steering_range_rad": None,
        }
    speed = np.concatenate(speeds, dtype=np.float64)
    acceleration, steering = np.concatenate(actions).T
    return {
        "frames": int(speed.size),
        "speed_mean_mps": float(speed.mean()),
        "speed_std_mps": float(speed.std()),
        "lane_changes": lane_changes,
        "acceleration_range_mps2": [float(acceleration.min()), float(acceleration.max())],
        "steering_range_rad": [float(steering.min()), float(steering.max())],
    }


def collect_dataset(
    config: Config,
    data_root: Path,
    *,
    repo_dir: Path,
    episode_filter: Callable[[dict[str, np.ndarray]], str | None] | None = None,
) -> Path:
    """Collect a dataset and publish its directory after all episodes are written."""
    settings = config["data"]
    seeds = collection_seeds(settings["seed_start"], settings["episodes"])
    min_frames = settings["min_frames"]
    if min_frames < 1 or settings["workers"] < 1:
        raise ValueError("Collection requires positive min_frames and workers")
    version = settings["version"]
    if Path(version).parts != (version,) or version == "..":
        raise ValueError("The dataset version must be a single directory name")
    dataset_dir = data_root / "datasets" / version
    if dataset_dir.exists():
        raise FileExistsError(f"Dataset already exists: {dataset_dir}")
    git = git_provenance(repo_dir)
    created_at = datetime.now(UTC).isoformat()
    started = perf_counter()
    dataset_dir.parent.mkdir(parents=True, exist_ok=True)

    dropped = Counter()
    episodes, speeds, actions = [], [], []
    lane_changes = 0
    with TemporaryDirectory(prefix=f".{version}-", dir=dataset_dir.parent) as staging:
        staging_dir = Path(staging)
        for seed, episode in zip(seeds, _collect_rollouts(config, seeds), strict=True):
            arrays = episode.arrays
            episode_id = f"episode_{seed:06d}"
            reason = _drop_reason(arrays, min_frames)
            if reason is None and episode_filter is not None:
                reason = episode_filter(arrays)
            filename = None
            if reason is None:
                filename = f"{episode_id}.npz"
                np.savez_compressed(staging_dir / filename, **arrays)
                speeds.append(arrays["ego"][:, 3].copy())
                actions.append(arrays["expert_action"])
                lane_changes += int(np.count_nonzero(np.diff(arrays["ego_lane_index"])))
            else:
                dropped[reason] += 1

            episodes.append(
                {
                    "episode_id": episode_id,
                    "seed": seed,
                    "env_config": episode.env_config,
                    "num_frames": len(arrays["t"]),
                    "crashed": bool(arrays["crashed"].any()),
                    "drop_reason": reason,
                    "file": filename,
                }
            )

        metadata = {
            "version": version,
            "created_at": created_at,
            "git": git,
            "config": config,
            "seed_range": {"start": seeds.start, "stop_exclusive": seeds.stop},
            "eval_seed_start": EVAL_SEED_START,
            "counts": {
                "collected": len(episodes),
                "kept": len(speeds),
                "dropped": sum(dropped.values()),
                "dropped_by_reason": dict(dropped),
            },
            "stats": _summarize(speeds, actions, lane_changes),
            "wall_clock_seconds": perf_counter() - started,
            "episodes": episodes,
        }
        (staging_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        staging_dir.rename(dataset_dir)
    return dataset_dir
