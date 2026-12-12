"""DAgger expert annotations, per-step mixing, and dataset aggregation."""

import json
import logging
from collections.abc import Iterable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime
from math import isclose
from numbers import Integral
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np
import torch
from gymnasium import Env
from highway_env.envs.common.abstract import AbstractEnv
from highway_env.envs.common.observation import KinematicObservation
from highway_env.envs.highway_env import HighwayEnv
from torch.utils.data import DataLoader

from hwil._dagger_road import optimize_relabel_road
from hwil.config import Config, git_provenance, resolve_data_root
from hwil.data import (
    EVAL_SEED_START,
    Episode,
    WorldFrame,
    capture_world_frame,
    collection_seeds,
    install_idm_ego,
)
from hwil.dataset import (
    EXPERT_FUTURE_FIELDS,
    Normalizer,
    WindowDataset,
    assert_window_splits_disjoint,
    compute_file_sha256,
    kept_episode_entries,
    load_dataset_metadata,
    load_episode_npz,
    parse_episode_int_id,
)
from hwil.split import load_split

BASE_VERSION = "v1"
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExpertLabel:
    """A counterfactual future and the expert's first applied physical command."""

    future: np.ndarray  # [N, 6] world-frame x, y, heading, speed, vx, vy.
    action: np.ndarray  # [2] acceleration in m/s² and steering in radians.
    valid: bool  # True if the cloned expert completed the horizon without a crash.


def clone_environment(env: Env) -> AbstractEnv:
    """Clone the live simulator, excluding Gym wrappers and resetting rendering."""
    clone = deepcopy(env.unwrapped)
    # HighwayEnv.__deepcopy__ omits the viewer and video wrapper. Headless mode
    # also keeps step() from opening a new viewer on a human-rendered source.
    clone.render_mode = None
    return clone


def expert_label(env: Env, prediction_steps: int = 10, *, optimize: bool = True) -> ExpertLabel:
    """Evaluate IDM/MOBIL on a clone; use optimize=False for upstream road queries."""
    if prediction_steps < 1:
        raise ValueError("prediction_steps must be positive")
    if env.unwrapped.vehicle.crashed:
        raise ValueError("Cannot query the expert after the live ego has crashed")

    clone = clone_environment(env)
    original = clone.vehicle
    expert = install_idm_ego(clone)
    expert.impact = original.impact
    expert.MIN_SPEED, expert.MAX_SPEED = original.MIN_SPEED, original.MAX_SPEED
    fast_road = optimize and type(clone) is HighwayEnv and optimize_relabel_road(clone.road)
    # Sorted Kinematics only builds observations. Other observers can consume
    # the simulator RNG, so keep the complete env.step() for those environments.
    advance_physics_only = (
        fast_road
        and type(clone.observation_type) is KinematicObservation
        and clone.observation_type.order == "sorted"
    )
    future = np.empty((prediction_steps, 6), dtype=np.float32)
    initial_action = None
    step_expert = expert.step

    def capture_first_step(dt: float) -> None:
        nonlocal initial_action
        step_expert(dt)
        if initial_action is None:
            initial_action = np.array(
                [expert.action["acceleration"], expert.action["steering"]], dtype=np.float32
            )

    # The road calls IDM/MOBIL at the simulation rate. Capture the action after
    # clipping on its first substep without asking IDM/MOBIL to act twice.
    expert.step = capture_first_step
    valid = True
    for index in range(prediction_steps):
        if advance_physics_only:
            clone.time += 1 / clone.config["policy_frequency"]
            clone._simulate(None)
        else:
            clone.step(None)
        if index == 0:
            del expert.step
        future[index] = (*expert.position, expert.heading, expert.speed, *expert.velocity)
        valid = valid and not expert.crashed
    if initial_action is None:
        raise ValueError("The clone must advance at least one simulation substep per policy step")
    return ExpertLabel(future, initial_action, valid)


def expert_relabel(env: Env, prediction_steps: int = 10, *, optimize: bool = True) -> np.ndarray:
    """Return world-frame expert ego states for t+1 through t+N.

    Use expert_label to also obtain the first command and check whether the
    expert branch completed the horizon without a collision.
    """
    return expert_label(env, prediction_steps, optimize=optimize).future


def beta_schedule(iteration: int, beta0: float, decay: float) -> float:
    """Return beta0 * decay**iteration; iteration zero is the original expert data."""
    if iteration < 0 or not 0.0 <= beta0 <= 1.0 or not 0.0 <= decay <= 1.0:
        raise ValueError("Require a nonnegative iteration and beta0 and decay in [0, 1]")
    return float(beta0 * decay**iteration)


def mixed_action[T](
    expert_action: T, learner_action: T, beta: float, rng: Random | np.random.Generator
) -> T:
    """Choose one command per policy step so expert interventions can occur mid-episode."""
    if not 0.0 <= beta <= 1.0:
        raise ValueError("beta must be in [0, 1]")
    return expert_action if rng.random() < beta else learner_action


def iteration_seeds(iteration: int, seed_start: int, episodes_per_iteration: int) -> range:
    """Allocate a distinct contiguous seed block to each DAgger iteration starting at one."""
    if iteration < 1 or seed_start < 0:
        raise ValueError("Require a positive DAgger iteration and nonnegative seed start")
    start = seed_start + (iteration - 1) * episodes_per_iteration
    return collection_seeds(start, episodes_per_iteration)


def _dataset_version(iteration: int) -> str:
    return f"{BASE_VERSION}-dagger{iteration}" if iteration else BASE_VERSION


def _validate_seeds(seeds: Iterable[int], used: set[int]) -> tuple[int, ...]:
    seeds = tuple(seeds)
    if any(isinstance(seed, bool) or not isinstance(seed, Integral) for seed in seeds):
        raise ValueError("Collection seeds must be integers")
    seeds = tuple(map(int, seeds))
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Collection seeds must be nonempty and unique within an iteration")
    for seed in seeds:
        collection_seeds(seed, 1)
    overlap = set(seeds) & used
    if overlap:
        raise ValueError(f"Collection seeds overlap an earlier dataset: {sorted(overlap)}")
    return seeds


def _load_lineage(root: Path, iteration: int) -> tuple[dict[str, Config], set[int]]:
    if iteration < 0:
        raise ValueError("iteration must be nonnegative")
    metadata = {}
    used: set[int] = set()
    for index in range(iteration + 1):
        version = _dataset_version(index)
        info = load_dataset_metadata(root / "datasets" / version)
        if info["version"] != version:
            raise ValueError(f"Expected dataset metadata for {version!r}")
        if index and (info["iteration"], info["parent_version"]) != (
            index,
            _dataset_version(index - 1),
        ):
            raise ValueError(f"Invalid DAgger lineage for {version!r}")
        # Include every attempted seed, even when the original v1 collector dropped its episode.
        seeds = _validate_seeds((entry["seed"] for entry in info["episodes"]), used)
        used.update(seeds)
        metadata[version] = info
    return metadata, used


@dataclass
class _RecordedFrame:
    timestamp: float
    frame: WorldFrame
    lane_index: int
    label: ExpertLabel | None
    crashed: bool
    terminated: bool
    truncated: bool
    off_road: bool


@dataclass
class _Recording:
    seed: int
    env: AbstractEnv
    env_config: Config
    frames: list[_RecordedFrame]


def _pack_frames(frames: Sequence[_RecordedFrame], horizon: int) -> dict[str, np.ndarray]:
    empty_future = np.zeros((horizon, 6), dtype=np.float32)
    empty_action = np.zeros(2, dtype=np.float32)
    return {
        "t": np.asarray([item.timestamp for item in frames], dtype=np.float64),
        "step": np.arange(1, len(frames) + 1, dtype=np.int32),
        "ego": np.stack([item.frame.ego for item in frames]),
        "ego_lane_index": np.asarray([item.lane_index for item in frames], dtype=np.int32),
        "expert_action": np.stack(
            [item.label.action if item.label is not None else empty_action for item in frames]
        ),
        "neighbors": np.stack([item.frame.neighbors for item in frames]),
        "neighbor_mask": np.stack([item.frame.neighbor_mask for item in frames]),
        "crashed": np.asarray([item.crashed for item in frames], dtype=np.bool_),
        "terminated": np.asarray([item.terminated for item in frames], dtype=np.bool_),
        "truncated": np.asarray([item.truncated for item in frames], dtype=np.bool_),
        "off_road": np.asarray([item.off_road for item in frames], dtype=np.bool_),
        "expert_future": np.stack(
            [item.label.future if item.label is not None else empty_future for item in frames]
        ),
        "expert_future_valid": np.asarray(
            [item.label is not None and item.label.valid for item in frames], dtype=np.bool_
        ),
    }


class DaggerRecorder:
    """Record one iteration from a live runner and publish its completed episodes atomically."""

    def __init__(
        self,
        data_root: str | Path | None = None,
        *,
        iteration: int,
        beta: float,
        policy_checkpoint: str | Path,
        seeds: Iterable[int],
        neighbors: int = 8,
        prediction_steps: int = 10,
        relabel_every: int = 1,
        dt: float = 0.2,
        repo_dir: str | Path = ".",
    ) -> None:
        if iteration < 1 or not 0 <= beta <= 1:
            raise ValueError("Require a positive iteration and beta in [0, 1]")
        if min(neighbors, prediction_steps) < 1 or not np.isfinite(dt) or dt <= 0:
            raise ValueError("Require positive neighbors, prediction_steps, and finite dt")
        if (
            isinstance(relabel_every, bool)
            or not isinstance(relabel_every, Integral)
            or relabel_every < 1
        ):
            raise ValueError("relabel_every must be a positive integer")
        root = Path(data_root) if data_root is not None else resolve_data_root()
        self.version = _dataset_version(iteration)
        self.directory = root / "datasets" / self.version
        if self.directory.exists():
            raise FileExistsError(f"Dataset already exists: {self.directory}")
        _, prior_seeds = _load_lineage(root, iteration - 1)
        self.seeds = _validate_seeds(seeds, prior_seeds)
        self.iteration = iteration
        self.beta = beta
        self.policy_checkpoint = str(Path(policy_checkpoint).expanduser().resolve())
        self.neighbors = neighbors
        self.prediction_steps = prediction_steps
        self.relabel_every = int(relabel_every)
        self.dt = dt
        self.repo_dir = Path(repo_dir)
        self._episodes: dict[int, Episode] = {}
        self._active: _Recording | None = None

    def start_episode(self, seed: int, env: Env) -> None:
        """Bind the already-reset environment for this episode."""
        if self._active is not None:
            raise RuntimeError("Finish the active episode before starting another")
        if seed not in self.seeds or seed in self._episodes:
            raise ValueError(f"Undeclared or already-recorded seed: {seed}")
        live = env.unwrapped
        if live.np_random_seed != seed:
            raise ValueError("The environment reset seed must match the declared episode seed")
        policy_hz = live.config["policy_frequency"]
        sim_hz = live.config["simulation_frequency"]
        if (
            policy_hz <= 0
            or sim_hz <= 0
            or sim_hz % policy_hz
            or not isclose(self.dt, 1 / policy_hz)
        ):
            raise ValueError("The simulation and policy frequencies must agree with recorder dt")
        if len(live.controlled_vehicles) != 1:
            raise ValueError("DAgger recording requires a single ego vehicle")
        settings = {"id": live.spec.id if live.spec else None, "config": deepcopy(live.config)}
        self._active = _Recording(seed, live, settings, [])

    def record_frame(
        self,
        *,
        terminated: bool = False,
        truncated: bool = False,
        label: ExpertLabel | None = None,
    ) -> ExpertLabel | None:
        """Capture the current anchor and return its label for per-step action mixing."""
        if self._active is None:
            raise RuntimeError("Start an episode before recording a frame")
        live, frames = self._active.env, self._active.frames
        ego = live.vehicle
        timestamp = live.steps / live.config["simulation_frequency"]
        if frames:
            prev = frames[-1]
            if prev.crashed or prev.terminated or prev.truncated:
                raise RuntimeError("Cannot record a frame after the terminal frame")
            if not isclose(timestamp - prev.timestamp, self.dt, abs_tol=1e-9):
                raise ValueError("Recorded frames must be consecutive policy steps")

        if ego.crashed:
            label = None
        else:
            if label is None:
                if len(frames) % self.relabel_every == 0:
                    label = expert_label(live, self.prediction_steps)
                else:
                    # Keep beta mixing available even when this anchor omits a future.
                    action_only = expert_label(live, prediction_steps=1)
                    label = ExpertLabel(
                        np.zeros((self.prediction_steps, 6), dtype=np.float32),
                        action_only.action,
                        valid=False,
                    )
            future = np.array(label.future, dtype=np.float32, copy=True)
            action = np.array(label.action, dtype=np.float32, copy=True)
            if future.shape != (self.prediction_steps, 6) or action.shape != (2,):
                raise ValueError("Expected expert future shape (N, 6) and action shape (2,)")
            if not np.isfinite(future).all() or not np.isfinite(action).all():
                raise ValueError("Expert future and action must be finite")
            label = ExpertLabel(future, action, bool(label.valid))
        frames.append(
            _RecordedFrame(
                timestamp,
                capture_world_frame(live, self.neighbors),
                int(ego.lane_index[2]),
                label,
                bool(ego.crashed),
                bool(terminated),
                bool(truncated),
                not ego.on_road,
            )
        )
        return label

    def end_episode(self) -> Episode:
        """Keep the completed episode, including its final crash frame if present."""
        if self._active is None or not self._active.frames:
            raise RuntimeError("No recorded episode to finish")
        active = self._active
        arrays = _pack_frames(active.frames, self.prediction_steps)
        episode = Episode(arrays, active.env_config)
        self._active = None
        self.add_episode(active.seed, episode)
        if arrays["crashed"].any():
            LOGGER.warning("Keeping DAgger crash in %s episode seed %s", self.version, active.seed)
        return episode

    def add_episode(self, seed: int, episode: Episode) -> None:
        """Accept a completed episode collected in another process."""
        if seed not in self.seeds or seed in self._episodes:
            raise ValueError(f"Undeclared or already-recorded seed: {seed}")
        if episode.arrays["expert_future"].shape != (
            len(episode.arrays["t"]),
            self.prediction_steps,
            6,
        ):
            raise ValueError("Collected episode does not match the recorder horizon")
        self._episodes[seed] = episode

    def save(self) -> Path:
        """Write a new dataset version after every declared episode is finished."""
        if self._active is not None or set(self._episodes) != set(self.seeds):
            raise RuntimeError("Finish all declared episodes before publishing the dataset")
        if self.directory.exists():
            raise FileExistsError(f"Dataset already exists: {self.directory}")
        episodes = []
        counts = {
            "collected": len(self.seeds),
            "kept": len(self.seeds),
            "dropped": 0,
            "crash_episodes": 0,
            "frames": 0,
            "labelled_frames": 0,
        }
        with TemporaryDirectory(prefix=f".{self.version}-", dir=self.directory.parent) as temp:
            staging = Path(temp)
            for seed in self.seeds:
                episode = self._episodes[seed]
                episode_id = f"episode_{seed:06d}"
                filename = f"{episode_id}.npz"
                np.savez_compressed(staging / filename, **episode.arrays)
                crashed = bool(episode.arrays["crashed"].any())
                num_frames = len(episode.arrays["t"])
                label_count = int(episode.arrays["expert_future_valid"].sum())
                counts["crash_episodes"] += crashed
                counts["frames"] += num_frames
                counts["labelled_frames"] += label_count
                episodes.append(
                    {
                        "episode_id": episode_id,
                        "seed": seed,
                        "env_config": episode.env_config,
                        "num_frames": num_frames,
                        "labelled_frames": label_count,
                        "crashed": crashed,
                        "drop_reason": None,
                        "file": filename,
                    }
                )
            metadata = {
                "version": self.version,
                "parent_version": _dataset_version(self.iteration - 1),
                "iteration": self.iteration,
                "beta": self.beta,
                "relabel_every": self.relabel_every,
                "policy_checkpoint": self.policy_checkpoint,
                "seeds": list(self.seeds),
                "eval_seed_start": EVAL_SEED_START,
                "git": git_provenance(self.repo_dir),
                "created_at": datetime.now(UTC).isoformat(),
                "sequence": {"prediction_steps": self.prediction_steps, "dt": self.dt},
                "counts": counts,
                "episodes": episodes,
            }
            (staging / "metadata.json").write_text(
                json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            staging.rename(self.directory)
        return self.directory


def load_dagger_datasets(
    config: Config, iteration: int, *, data_root: str | Path | None = None
) -> dict[str, WindowDataset]:
    """Aggregate v1 train and DAgger versions through iteration, preserving the v1 holdouts."""
    root = Path(data_root) if data_root is not None else resolve_data_root()
    lineage, _ = _load_lineage(root, iteration)
    datasets_dir = root / "datasets"
    base_dir = datasets_dir / BASE_VERSION
    split_path = base_dir / "splits" / "split.json"
    split = load_split(split_path)
    sequence = config["sequence"]
    prediction_steps = sequence["prediction_steps"]
    window_settings = {
        "history_frames": sequence["history_frames"],
        "prediction_steps": prediction_steps,
        "max_neighbors": config["data"]["neighbors"],
    }

    # Verify episode IDs as well as seed lineage; different IDs can normalize
    # to the same integer used by the model-facing dataset metadata.
    base_files = {
        parse_episode_int_id(entry["episode_id"]): entry["file"]
        for entry in kept_episode_entries(lineage[BASE_VERSION])
    }
    train_episodes = [
        (episode_id, load_episode_npz(base_dir / base_files[parse_episode_int_id(episode_id)]))
        for episode_id in split["train"]
    ]
    occupied_ids = {parse_episode_int_id(ep_id) for ids in split.values() for ep_id in ids}
    for index in range(1, iteration + 1):
        version = _dataset_version(index)
        metadata = lineage[version]
        collected_sequence = metadata["sequence"]
        if collected_sequence["prediction_steps"] != prediction_steps or not isclose(
            collected_sequence["dt"], sequence["dt"]
        ):
            raise ValueError(f"Sequence settings of {version!r} do not match the training config")
        for entry in metadata["episodes"]:
            episode_id = entry["episode_id"]
            numeric_id = parse_episode_int_id(episode_id)
            if numeric_id in occupied_ids or numeric_id != entry["seed"]:
                raise ValueError(f"Invalid or reused DAgger episode ID {episode_id!r}")
            episode = load_episode_npz(datasets_dir / version / entry["file"])
            if not episode.keys() >= EXPERT_FUTURE_FIELDS:
                raise ValueError(f"DAgger episode {episode_id!r} is missing expert labels")
            occupied_ids.add(numeric_id)
            train_episodes.append((episode_id, episode))

    datasets = {
        "train": WindowDataset(train_episodes, **window_settings),
        **{
            name: WindowDataset.from_split(base_dir, split[name], **window_settings)
            for name in ("val", "test")
        },
    }
    assert_window_splits_disjoint(datasets)
    normalizer = Normalizer.fit(
        datasets["train"],
        std_floor=config["dataset"]["std_floor"],
        data_version=_dataset_version(iteration),
        split_file_sha256=compute_file_sha256(split_path),
    )
    for dataset in datasets.values():
        dataset.with_normalizer(normalizer)
    return datasets


def make_dagger_dataloaders(
    config: Config, iteration: int, *, data_root: str | Path | None = None
) -> dict[str, DataLoader]:
    """Wrap aggregated datasets for retraining with deterministic train shuffling."""
    datasets = load_dagger_datasets(config, iteration, data_root=data_root)
    dataset_config = config["dataset"]
    batch_size = config.get("train", {}).get("batch_size", dataset_config["batch_size"])
    generator = torch.Generator().manual_seed(dataset_config["loader_seed"])
    return {
        "train": DataLoader(
            datasets["train"], batch_size=batch_size, shuffle=True, generator=generator
        ),
        "val": DataLoader(datasets["val"], batch_size=batch_size, shuffle=False),
        "test": DataLoader(datasets["test"], batch_size=batch_size, shuffle=False),
    }
