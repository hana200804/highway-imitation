"""Replay a closed-loop episode and render a top-down diagnostic GIF."""

from __future__ import annotations

import argparse
from copy import deepcopy
from math import ceil
from pathlib import Path

import numpy as np
import torch
from highway_env.envs.common.abstract import AbstractEnv
from highway_env.vehicle.behavior import IDMVehicle
from highway_env.vehicle.kinematics import Vehicle

from hwil.config import Config, resolve_data_root
from hwil.data import install_idm_ego
from hwil.dataset import Normalizer
from hwil.eval import StepTrace, evaluate_episode, load_eval_config
from hwil.replay_plot import (
    WINDOW_AHEAD_M,
    WINDOW_BEHIND_M,
    FrameSnapshot,
    VehicleBox,
    render_snapshot_rgb,
    save_gif,
)
from hwil.safety import SafetyReason
from hwil.train import load_checkpoint
from hwil.transforms import ego_to_world

REPO_DIR = Path(__file__).resolve().parents[1]
POLICIES = ("expert", "mlp", "transformer")
DENSITIES = ("normal", "dense")

try:
    from hwil.dagger import expert_relabel as _dagger_expert_relabel
except ModuleNotFoundError as error:
    if error.name != "hwil.dagger":
        raise
    _dagger_expert_relabel = None


def counterfactual_expert_waypoints(env: AbstractEnv, prediction_steps: int) -> np.ndarray:
    """Return world-frame (N, 2) expert future positions from the same state."""
    if _dagger_expert_relabel is not None and not isinstance(env.vehicle, IDMVehicle):
        return _dagger_expert_relabel(env, prediction_steps, optimize=False)[:, :2]

    # Adapt the Phase 6 expert relabel rollout for branches without hwil.dagger.
    if prediction_steps < 1:
        raise ValueError("prediction_steps must be positive")
    if env.vehicle.crashed:
        raise ValueError("Cannot query the expert after the live ego has crashed")

    clone = deepcopy(env)
    clone.render_mode = None
    original = clone.vehicle
    expert = original
    if not isinstance(original, IDMVehicle):
        expert = install_idm_ego(clone)
        expert.impact = original.impact
        expert.MIN_SPEED, expert.MAX_SPEED = original.MIN_SPEED, original.MAX_SPEED

    future = np.empty((prediction_steps, 2), dtype=np.float32)
    for index in range(prediction_steps):
        clone.step(None)
        future[index] = expert.position
    return future


def _vehicle_box(vehicle: Vehicle, *, crashed: bool | None = None) -> VehicleBox:
    return VehicleBox(
        x=float(vehicle.position[0]),
        y=float(vehicle.position[1]),
        heading=float(vehicle.heading),
        speed=float(vehicle.speed),
        length=vehicle.LENGTH,
        width=vehicle.WIDTH,
        crashed=vehicle.crashed if crashed is None else crashed,
    )


def _extract_snapshot(
    trace: StepTrace,
    *,
    horizon: int,
    dt: float,
    prediction_steps: int,
    policy_label: str,
    density: str,
    env_seed: int,
) -> FrameSnapshot:
    pre_ego = trace.pre_env.vehicle
    post_ego = trace.post_env.vehicle
    lane_indices = trace.pre_env.road.network.all_side_lanes(pre_ego.lane_index)
    lanes = [trace.pre_env.road.network.get_lane(idx) for idx in lane_indices]
    lane_centers = tuple(float(lane.start[1]) for lane in lanes)
    lane_width = float(lanes[0].width) if lanes else 4.0

    x_min = pre_ego.position[0] - WINDOW_BEHIND_M - Vehicle.LENGTH
    x_max = pre_ego.position[0] + WINDOW_AHEAD_M + Vehicle.LENGTH
    # The highway road keeps the same vehicles in order throughout a policy step.
    neighbors = tuple(
        _vehicle_box(before, crashed=after.crashed)
        for before, after in zip(
            trace.pre_env.road.vehicles, trace.post_env.road.vehicles, strict=True
        )
        if before is not pre_ego and x_min <= before.position[0] <= x_max
    )
    pred_world = (
        ego_to_world(trace.waypoints, pre_ego.position, pre_ego.heading)
        if trace.waypoints is not None
        else None
    )

    return FrameSnapshot(
        step=trace.step,
        horizon=horizon,
        time_s=trace.step * dt,
        policy_label=policy_label,
        density=density,
        env_seed=env_seed,
        lane_centers_y=lane_centers,
        lane_width_m=lane_width,
        ego=_vehicle_box(pre_ego),
        post_ego=_vehicle_box(post_ego),
        post_off_road=trace.recorded.off_road,
        neighbors=neighbors,
        pred_waypoints_world=pred_world,
        expert_waypoints_world=counterfactual_expert_waypoints(trace.pre_env, prediction_steps),
        safety_accepted=trace.safety_reason == SafetyReason.OK.value
        if trace.waypoints is not None
        else None,
        safety_reason=trace.safety_reason or "EXPERT",
        cmd_accel=trace.command.acceleration,
        cmd_steer=trace.command.steering,
    )


def _checkpoint_path(data_root: Path, policy: str, train_seed: int) -> Path:
    return data_root / "runs" / policy / f"seed{train_seed}" / "best.pt"


def render_episode(
    config: Config,
    *,
    policy: str,
    train_seed: int | None,
    env_seed: int,
    density: str,
    out_path: Path,
    start_step: int = 1,
    end_step: int | None = None,
    fps: float = 5.0,
    data_root: Path | None = None,
) -> tuple[Config, int]:
    """Replay one episode via evaluate_episode and save the requested step range as a GIF."""
    if policy not in POLICIES:
        raise ValueError(f"Unsupported policy {policy!r}; expected one of {POLICIES}")
    if density not in DENSITIES:
        raise ValueError(f"Unsupported density {density!r}; expected one of {DENSITIES}")
    if start_step < 1:
        raise ValueError("start_step must be >= 1")
    if end_step is not None and end_step < start_step:
        raise ValueError("end_step must be >= start_step")
    if policy != "expert" and train_seed is None:
        raise ValueError(f"--train-seed is required for learned policy {policy!r}")

    env_cfg = deepcopy(config["traffic_envs"][density])
    learned: tuple[torch.nn.Module, Normalizer] | None = None
    if policy == "expert":
        policy_label = "Expert (IDM/MOBIL)"
    else:
        assert train_seed is not None
        root = data_root if data_root is not None else resolve_data_root()
        ckpt_path = _checkpoint_path(root, policy, train_seed)
        model, checkpoint = load_checkpoint(ckpt_path)
        normalizer = Normalizer.from_dict(checkpoint["normalization_stats"])
        learned = (model, normalizer)
        env_cfg["config"] = {**env_cfg["config"], "action": config["learned_action"]}
        title_name = "MLP" if policy == "mlp" else "Transformer"
        policy_label = f"{title_name} (seed {train_seed})"

    dt = float(config["sequence"]["dt"])
    prediction_steps = int(config["sequence"]["prediction_steps"])
    horizon = ceil(env_cfg["config"]["duration"] * env_cfg["config"]["policy_frequency"])
    trace_steps = range(start_step, min(end_step or horizon, horizon) + 1)
    frames: list[np.ndarray] = []

    def on_step(trace: StepTrace) -> None:
        snap = _extract_snapshot(
            trace,
            horizon=horizon,
            dt=dt,
            prediction_steps=prediction_steps,
            policy_label=policy_label,
            density=density,
            env_seed=env_seed,
        )
        frames.append(render_snapshot_rgb(snap))

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        metrics = evaluate_episode(
            {**config, "env": env_cfg},
            env_seed,
            learned,
            step_callback=on_step,
            trace_steps=trace_steps,
        )
    finally:
        torch.set_num_threads(previous_threads)

    save_gif(frames, out_path, fps=fps)
    return metrics, len(frames)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True, choices=POLICIES, help="Policy to replay")
    parser.add_argument(
        "--train-seed",
        type=int,
        default=None,
        help="Checkpoint training seed (required for mlp and transformer; ignored for expert)",
    )
    parser.add_argument("--env-seed", required=True, type=int, help="Environment seed to replay")
    parser.add_argument("--density", required=True, choices=DENSITIES, help="Traffic density mode")
    parser.add_argument("--out", required=True, type=Path, help="Output GIF file path")
    parser.add_argument("--start-step", type=int, default=1, help="First 1-based step to render")
    parser.add_argument(
        "--end-step", type=int, default=None, help="Last 1-based step to render (inclusive)"
    )
    parser.add_argument(
        "--fps", type=float, default=5.0, help="Playback frame rate for the output GIF"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_DIR / "configs" / "eval_closed_loop.yaml",
        help="Evaluation YAML configuration",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = load_eval_config(args.config)
    metrics, num_frames = render_episode(
        config,
        policy=args.policy,
        train_seed=args.train_seed,
        env_seed=args.env_seed,
        density=args.density,
        out_path=args.out,
        start_step=args.start_step,
        end_step=args.end_step,
        fps=args.fps,
    )
    size_kb = args.out.stat().st_size / 1024.0
    print(
        f"Rendered {num_frames} frames -> {args.out} ({size_kb:.1f} KiB) | "
        f"steps_survived={metrics['steps_survived']} crashed={metrics['crashed']} | "
        f"distance_m={metrics['distance_m']:.2f} fallback_count={metrics['fallback_count']}"
    )


if __name__ == "__main__":
    main()
