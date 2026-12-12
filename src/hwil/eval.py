"""Run closed-loop HighwayEnv rollouts and measure the ego's applied actions."""

from collections import deque
from collections.abc import Callable, Iterable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from math import ceil, dist, isclose
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Protocol

import gymnasium as gym
import numpy as np
import torch
from highway_env.envs.common.abstract import AbstractEnv
from highway_env.envs.common.action import ContinuousAction
from highway_env.vehicle.kinematics import Vehicle
from torch import Tensor, nn

from hwil.config import Config, load_inherited_config
from hwil.controller import (
    ControlCommand,
    PurePursuitController,
    load_controller_config,
    to_env_action,
)
from hwil.data import (
    EVAL_SEED_START,
    WorldFrame,
    capture_world_frame,
    install_idm_ego,
    load_data_config,
)
from hwil.dataset import Normalizer, build_history
from hwil.models import PixelPolicy
from hwil.pixels import build_pixel_history, latest_pixel_frame
from hwil.safety import SafetyLayer, SafetyReason


class InstructionSource(Protocol):
    """Supply episode-local instruction tensors and observe their outcome."""

    def before_predict(self, env: AbstractEnv, step: int, batch: dict[str, Tensor]) -> None: ...

    def after_step(self, env: AbstractEnv) -> None: ...

    def metrics(self) -> Config: ...


def load_eval_config(path: Path) -> Config:
    """Use collection settings for traffic and controller settings for learned actions."""
    config = load_inherited_config(path)
    data = load_data_config(path.parent / config["data_config"])
    control = load_controller_config(path.parent / config["controller_config"])
    traffic = config["evaluation"]["traffic"]
    if traffic.keys() != {"normal", "dense"} or traffic["normal"]:
        raise ValueError("Use the unchanged collection settings for normal traffic")
    if set(traffic["dense"]) - {"vehicles_density", "vehicles_count"}:
        raise ValueError("Dense traffic may only vary vehicle density or count")
    if (
        not traffic["dense"]
        or any(value < data["env"]["config"][key] for key, value in traffic["dense"].items())
        or not any(value > data["env"]["config"][key] for key, value in traffic["dense"].items())
    ):
        raise ValueError("Dense traffic must increase vehicle density or count")
    training_seeds = config["evaluation"]["training_seeds"]
    if not training_seeds or len(set(training_seeds)) != len(training_seeds):
        raise ValueError("training_seeds must contain distinct checkpoint seeds")
    if config["evaluation"]["workers"] < 1:
        raise ValueError("At least one worker is required")
    return {
        **config,
        "data": data["data"],
        "sequence": data["sequence"],
        "controller": control["controller"],
        "safety": control["safety"],
        "learned_action": control["env"]["config"]["action"],
        "traffic_envs": {
            name: {"id": data["env"]["id"], "config": {**data["env"]["config"], **overrides}}
            for name, overrides in traffic.items()
        },
    }


def held_out_seeds(start: int, count: int, data_seeds: Iterable[int]) -> range:
    """Validate a reserved evaluation range against every attempted collection seed."""
    if start < EVAL_SEED_START or count < 1:
        raise ValueError(
            f"Evaluation requires positive episode count and seeds >= {EVAL_SEED_START}"
        )
    seeds = range(start, start + count)
    overlap = set(data_seeds).intersection(seeds)
    if overlap:
        raise ValueError(f"Evaluation seeds overlap data collection seeds: {sorted(overlap)}")
    return seeds


def build_online_batch(frames: Iterable[WorldFrame], normalizer: Normalizer) -> dict[str, Tensor]:
    """Use the dataset's history transform and normalization for a batch of one."""
    ego, neighbors, masks = zip(
        *((frame.ego, frame.neighbors, frame.neighbor_mask) for frame in frames),
        strict=True,
    )
    inputs = build_history(np.stack(ego), np.stack(neighbors), np.stack(masks))
    normalized = normalizer.normalize_batch(inputs)
    return {key: torch.from_numpy(value).unsqueeze(0) for key, value in normalized.items()}


class LearnedDriver:
    """Episode-local history, safety counters, and actuator controller for one checkpoint."""

    def __init__(
        self,
        config: Config,
        model: nn.Module,
        normalizer: Normalizer,
        instruction_source: InstructionSource | None = None,
        vision_encoder: Callable[[np.ndarray], Tensor] | None = None,
    ) -> None:
        self.model = model
        self.instruction_source = instruction_source
        self.vision_encoder = vision_encoder
        self.normalizer = normalizer
        self.history_frames = config["sequence"]["history_frames"]
        self.history: deque[WorldFrame] = deque(maxlen=self.history_frames)
        observation = config.get("env", {}).get("config", {}).get("observation", {})
        self.pixel_history: deque[np.ndarray] | None = (
            deque(maxlen=self.history_frames)
            if observation.get("type") == "GrayscaleObservation"
            else None
        )
        self.vision_history: deque[Tensor] = deque(maxlen=self.history_frames)
        needs_vision = isinstance(model, PixelPolicy) and model.vision_embedding_dim is not None
        if needs_vision != (vision_encoder is not None) or (
            needs_vision and self.pixel_history is None
        ):
            raise ValueError("Frozen vision rollouts require grayscale frames and a frame encoder")
        self.neighbors = config["data"]["neighbors"]
        self.controller = PurePursuitController.from_config(config)
        self.safety = SafetyLayer.from_config(config)
        self.warmup_steps = 0
        self.inference_ms: list[float] = []
        self.obs_age_ms: list[float] = []
        self.last_waypoints: np.ndarray | None = None
        self.last_reason: str | None = None
        self.last_command: ControlCommand | None = None
        self.first_rejection_step: int | None = None

    def _input_batch(
        self, env: AbstractEnv, step: int, observation: np.ndarray | None
    ) -> dict[str, Tensor] | None:
        if self.pixel_history is None:
            self.history.append(capture_world_frame(env, self.neighbors))
            if len(self.history) < self.history_frames:
                return None
            return build_online_batch(self.history, self.normalizer)

        # Collection starts after the first action, so the reset image is not in the history.
        if step > 1:
            if observation is None:
                raise ValueError("Pixel evaluation requires the previous step's observation")
            frame = latest_pixel_frame(observation)
            self.pixel_history.append(frame)
            if self.vision_encoder is not None:
                self.vision_history.append(self.vision_encoder(frame[None])[0])
        if len(self.pixel_history) < self.history_frames:
            return None
        if self.vision_encoder is not None:
            batch = {"vision_features": torch.stack(list(self.vision_history)).unsqueeze(0)}
        else:
            frames = np.stack(self.pixel_history)
            history = build_pixel_history(
                frames, t=len(frames) - 1, history_frames=self.history_frames
            )
            batch = {"pixels": torch.from_numpy(history).unsqueeze(0)}
        if isinstance(self.model, PixelPolicy) and self.model.use_ego_speed:
            # The current vehicle state is aligned with the most recent post-step image.
            batch["ego_speed"] = torch.tensor([[env.vehicle.speed]], dtype=torch.float32)
        return batch

    @torch.inference_mode()
    def act(
        self,
        env: AbstractEnv,
        step: int,
        *,
        observation: np.ndarray | None = None,
        trace: bool = False,
    ) -> np.ndarray:
        obs_timestamp = perf_counter()
        batch = self._input_batch(env, step, observation)
        waypoints = None
        if batch is None:
            self.warmup_steps += 1
            self.last_reason = "WARMUP"
            command = ControlCommand(0.0, 0.0)
        else:
            if self.instruction_source is not None:
                self.instruction_source.before_predict(env, step, batch)
            started = perf_counter()
            prediction = self.model(batch)
            self.inference_ms.append((perf_counter() - started) * 1000.0)
            waypoints = self.normalizer.denormalize_target(prediction)[0].numpy()
            now = perf_counter()
            self.obs_age_ms.append((now - obs_timestamp) * 1000.0)
            speed = env.vehicle.speed
            decision = self.safety.check(waypoints, obs_timestamp, now, speed)
            self.last_reason = decision.reason.value
            if decision.accepted:
                command = self.controller.step(waypoints, speed)
            else:
                if self.first_rejection_step is None:
                    self.first_rejection_step = step
                self.controller.reset()
                command = decision.fallback
        if trace:
            self.last_waypoints = waypoints.copy() if waypoints is not None else None
            self.last_command = command
        return to_env_action(*command, env.action_type)


@dataclass(frozen=True)
class Step:
    """The ego state after a policy step and the last physical action applied in it."""

    speed: float
    acceleration: float
    steering: float
    distance: float
    off_road: bool
    lane_changed: bool


def _control_metrics(steps: Sequence[Step], dt: float) -> Config:
    adjacent = list(zip(steps, steps[1:], strict=False))
    return {
        "steps_survived": len(steps),
        "distance_m": sum(s.distance for s in steps),
        "mean_speed_mps": mean(s.speed for s in steps),
        "mean_abs_jerk_mps3": (
            mean(abs(b.acceleration - a.acceleration) / dt for a, b in adjacent)
            if adjacent
            else 0.0
        ),
        "mean_abs_steering_rate_radps": (
            mean(abs(b.steering - a.steering) / dt for a, b in adjacent) if adjacent else 0.0
        ),
        "off_road_steps": sum(s.off_road for s in steps),
        "lane_changes": sum(s.lane_changed for s in steps),
    }


def _failure_context(env: AbstractEnv) -> Config:
    ego = env.vehicle
    _, lateral = ego.lane.local_coordinates(ego.position)
    result = {
        "final_on_road": ego.on_road,
        "final_speed_mps": ego.speed,
        "final_lane": ego.lane_index[2],
        "final_lane_offset_m": lateral,
        "final_heading_rad": ego.heading,
        "nearest_crashed_dx_m": None,
        "nearest_crashed_dy_m": None,
        "nearest_crashed_speed_mps": None,
    }
    if ego.crashed:
        nearest = min(
            (other for other in env.road.vehicles if other is not ego and other.crashed),
            key=lambda other: dist(ego.position, other.position),
            default=None,
        )
        if nearest is not None:
            dx, dy = nearest.position - ego.position
            result.update(
                nearest_crashed_dx_m=dx,
                nearest_crashed_dy_m=dy,
                nearest_crashed_speed_mps=nearest.speed,
            )
    return result


class RolloutHook(Protocol):
    def start(self, env: AbstractEnv, seed: int) -> None: ...

    def action(self, env: AbstractEnv, action: np.ndarray) -> np.ndarray: ...

    def finish(self, *, terminated: bool, truncated: bool) -> None: ...


@dataclass(frozen=True)
class StepTrace:
    """Detached simulator states and decision for one diagnostic step."""

    step: int
    pre_env: AbstractEnv
    post_env: AbstractEnv
    waypoints: np.ndarray | None
    safety_reason: str | None
    command: ControlCommand
    recorded: Step


@dataclass(frozen=True)
class EgoSnapshot:
    """Lightweight ego state snapshot safe for pixel environments with pygame viewers."""

    speed: float
    lane: int
    lane_offset_m: float
    heading_rad: float
    position_x: float
    position_y: float
    on_road: bool
    crashed: bool


@dataclass(frozen=True)
class StepTelemetry:
    """Lightweight per-step diagnostic record without deep-copying the simulator."""

    step: int
    pre_ego: EgoSnapshot
    post_ego: EgoSnapshot
    waypoints: np.ndarray | None
    safety_reason: str | None
    command: ControlCommand
    recorded: Step
    terminated: bool
    truncated: bool


type StepCallback = Callable[[StepTrace], None]
type StepObserver = Callable[[StepTelemetry], None]


def _ego_snapshot(env: AbstractEnv) -> EgoSnapshot:
    ego = env.vehicle
    _, lateral = ego.lane.local_coordinates(ego.position)
    return EgoSnapshot(
        speed=float(ego.speed),
        lane=int(ego.lane_index[2]),
        lane_offset_m=float(lateral),
        heading_rad=float(ego.heading),
        position_x=float(ego.position[0]),
        position_y=float(ego.position[1]),
        on_road=bool(ego.on_road),
        crashed=bool(ego.crashed),
    )


def _emit_step_diagnostics(
    *,
    step: int,
    horizon: int,
    env: AbstractEnv,
    ego: Vehicle,
    driver: LearnedDriver | None,
    recorded: Step,
    terminated: bool,
    truncated: bool,
    callback: StepCallback | None,
    observer: StepObserver | None,
    pre_env: AbstractEnv | None,
    pre_ego: EgoSnapshot | None,
) -> None:
    command = (
        driver.last_command
        if driver is not None
        else ControlCommand(recorded.acceleration, recorded.steering)
    )
    assert command is not None
    if callback is not None:
        assert pre_env is not None
        callback(
            StepTrace(
                step=step,
                pre_env=pre_env,
                post_env=deepcopy(env),
                waypoints=driver.last_waypoints if driver is not None else None,
                safety_reason=driver.last_reason if driver is not None else None,
                command=command,
                recorded=recorded,
            )
        )
    if observer is not None:
        assert pre_ego is not None
        waypoints = (
            driver.last_waypoints.copy()
            if driver is not None and driver.last_waypoints is not None
            else None
        )
        observer(
            StepTelemetry(
                step=step,
                pre_ego=pre_ego,
                post_ego=_ego_snapshot(env),
                waypoints=waypoints,
                safety_reason=driver.last_reason if driver is not None else None,
                command=command,
                recorded=recorded,
                terminated=bool(terminated or ego.crashed),
                truncated=bool(
                    truncated or (step == horizon and not terminated and not ego.crashed)
                ),
            )
        )


def evaluate_episode(
    config: Config,
    seed: int,
    policy: tuple[nn.Module, Normalizer] | None = None,
    *,
    instruction_source: InstructionSource | None = None,
    vision_encoder: Callable[[np.ndarray], Tensor] | None = None,
    prepare_env: Callable[[AbstractEnv], None] | None = None,
    hook: RolloutHook | None = None,
    step_callback: StepCallback | None = None,
    step_observer: StepObserver | None = None,
    trace_steps: range | None = None,
) -> Config:
    """Run one seed; optionally report detached traces or lightweight step telemetry."""
    settings = config["env"]
    if instruction_source is not None and policy is None:
        raise ValueError("An instruction source requires a learned policy")
    driver = (
        LearnedDriver(config, *policy, instruction_source, vision_encoder)
        if policy is not None
        else None
    )
    if hook is not None and driver is None:
        raise ValueError("A rollout hook requires a learned policy")
    dt = config["sequence"]["dt"]
    steps: list[Step] = []

    with gym.make(settings["id"], config=settings["config"]) as wrapped:
        env = wrapped.unwrapped
        policy_hz = env.config["policy_frequency"]
        sim_hz = env.config["simulation_frequency"]
        if policy_hz <= 0 or sim_hz % policy_hz or not isclose(dt, 1 / policy_hz):
            raise ValueError("Simulation and policy frequencies must agree with sequence.dt")
        if env.config["controlled_vehicles"] != 1 or env.config["duration"] <= 0:
            raise ValueError("Evaluation requires a single ego and a positive duration")
        horizon = ceil(env.config["duration"] * policy_hz)
        observation, _ = wrapped.reset(seed=seed)
        if prepare_env is not None:
            prepare_env(env)
        if driver is None:
            ego = install_idm_ego(env)
            idle = env.action_type.actions_indexes["IDLE"]
        else:
            ego = env.vehicle
            if not isinstance(env.action_type, ContinuousAction):
                raise ValueError("Learned policy requires ContinuousAction")
        if hook is not None:
            hook.start(env, seed)

        position, lane = ego.position.copy(), ego.lane_index
        for step in range(1, horizon + 1):
            in_window = trace_steps is None or step in trace_steps
            callback = step_callback if in_window else None
            observer = step_observer if in_window else None
            trace_step = callback is not None or observer is not None
            action = (
                idle
                if driver is None
                else driver.act(env, step, observation=observation, trace=trace_step)
            )
            if hook is not None:
                action = hook.action(env, action)
            pre_env = deepcopy(env) if callback is not None else None
            pre_ego = _ego_snapshot(env) if observer is not None else None
            observation, _, terminated, truncated, _ = wrapped.step(action)
            if instruction_source is not None:
                instruction_source.after_step(env)
            recorded = Step(
                speed=ego.speed,
                acceleration=ego.action["acceleration"],
                steering=ego.action["steering"],
                distance=dist(position, ego.position),
                off_road=not ego.on_road,
                lane_changed=ego.lane_index != lane,
            )
            steps.append(recorded)
            if trace_step:
                _emit_step_diagnostics(
                    step=step,
                    horizon=horizon,
                    env=env,
                    ego=ego,
                    driver=driver,
                    recorded=recorded,
                    terminated=terminated,
                    truncated=truncated,
                    callback=callback,
                    observer=observer,
                    pre_env=pre_env,
                    pre_ego=pre_ego,
                )
            if terminated or truncated or ego.crashed:
                break
            position, lane = ego.position.copy(), ego.lane_index

        if hook is not None:
            hook.finish(
                terminated=bool(terminated or ego.crashed),
                truncated=bool(
                    truncated or (step == horizon and not terminated and not ego.crashed)
                ),
            )
        rejected = driver.safety.rejected_checks if driver else 0
        counts = driver.safety.counts if driver else {}
        return {
            "crashed": ego.crashed,
            **_control_metrics(steps, dt),
            "warmup_steps": driver.warmup_steps if driver else 0,
            "safety_checks": driver.safety.total_checks if driver else 0,
            "rejections": rejected,
            "fallback_count": rejected,
            **{
                f"reject_{reason.value}": counts.get(reason, 0)
                for reason in SafetyReason
                if reason is not SafetyReason.OK
            },
            "mean_inference_ms": mean(driver.inference_ms)
            if driver and driver.inference_ms
            else None,
            "mean_obs_age_ms": mean(driver.obs_age_ms) if driver and driver.obs_age_ms else None,
            "first_rejection_step": driver.first_rejection_step if driver else None,
            "last_safety_reason": driver.last_reason if driver else None,
            **_failure_context(env),
            **(instruction_source.metrics() if instruction_source is not None else {}),
        }
