"""Reproducible closed-loop failure diagnostics for language-conditioned waypoint policies."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from random import Random
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from highway_env.envs.common.abstract import AbstractEnv
from highway_env.envs.common.action import ContinuousAction
from torch import Tensor, nn

from hwil.config import Config
from hwil.controller import PurePursuitController, to_env_action
from hwil.dataset import Normalizer, compute_file_sha256
from hwil.eval import RolloutHook, StepObserver, StepTelemetry, evaluate_episode
from hwil.language import (
    Instruction,
    InstructionValidator,
    Reason,
    ValidatorConfig,
    WordTokenizer,
    sample_paraphrase,
)
from hwil.language_eval import InstructionRollout, instruction_scene
from hwil.pixels import build_pixel_history, latest_pixel_frame
from hwil.safety import SafetyConfig
from hwil.transforms import world_to_ego


@dataclass(frozen=True)
class PredictorInputRecord:
    """Exact instruction and ego-speed tensors observed right before model inference."""

    step: int
    elapsed_before: int
    in_response_window: bool
    decoded_tokens: str | None
    token_ids: tuple[int, ...]
    mask_sum: int
    ego_speed_input: float | None


class TracingInstructionSource:
    """Wrap InstructionRollout to record the exact predictor inputs downstream of validation."""

    def __init__(self, inner: InstructionRollout, tokenizer: WordTokenizer) -> None:
        self.inner = inner
        self.tokenizer = tokenizer
        self.inputs_by_step: dict[int, PredictorInputRecord] = {}

    def before_predict(self, env: AbstractEnv, step: int, batch: dict[str, Tensor]) -> None:
        elapsed_before = self.inner.elapsed
        self.inner.before_predict(env, step, batch)
        tokens = batch.get("instr_tokens")
        token_ids = tuple(tokens[0].tolist()) if tokens is not None else ()
        mask_sum = int(batch["instr_mask"][0].sum().item()) if tokens is not None else 0
        ego_speed = float(batch["ego_speed"][0, 0].item()) if "ego_speed" in batch else None
        self.inputs_by_step[step] = PredictorInputRecord(
            step=step,
            elapsed_before=elapsed_before,
            in_response_window=elapsed_before < self.inner.response_steps,
            decoded_tokens=self.tokenizer.decode(token_ids) if tokens is not None else None,
            token_ids=token_ids,
            mask_sum=mask_sum,
            ego_speed_input=ego_speed,
        )

    def after_step(self, env: AbstractEnv) -> None:
        self.inner.after_step(env)

    def metrics(self) -> Config:
        return self.inner.metrics()


def select_feasible_request(
    env: AbstractEnv,
    preferred: int,
    pools: Mapping[Instruction, Sequence[str]],
    validator: InstructionValidator,
    seed: int,
) -> str:
    """Mirror scripts/eval_language.py:choose_request without importing scripts."""
    labels = tuple(Instruction)
    ego, scene = instruction_scene(env)
    rng = Random(seed)
    for label in labels[preferred:] + labels[:preferred]:
        text = sample_paraphrase(label, pools, rng)
        decision = validator.assess(text, ego, scene)
        if decision.accepted or decision.reason == Reason.INVALID_SCENE:
            return text
    raise ValueError("The held-out pool must have an accepted KEEP_LANE phrase")


def analyze_waypoints(
    waypoints: np.ndarray,
    ego_speed: float,
    controller: PurePursuitController,
    safety_config: SafetyConfig,
) -> dict[str, Any]:
    """Decompose ego-frame waypoints into intent, controller geometry, and safety kinematics."""
    pts = np.asarray(waypoints, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 2:
        raise ValueError(f"Expected waypoints with shape (N>=2, 2), got {pts.shape}")

    steps_xy = np.diff(pts, axis=0, prepend=[[0.0, 0.0]])
    chord_speeds = np.hypot(steps_xy[:, 0], steps_xy[:, 1]) / safety_config.dt
    prev_speeds = np.concatenate(([float(ego_speed)], chord_speeds[:-1]))
    intervals = np.array(
        [safety_config.dt / 2.0] + [safety_config.dt] * (len(chord_speeds) - 1),
        dtype=np.float64,
    )
    implied_accels = (chord_speeds - prev_speeds) / intervals
    worst_idx = int(np.argmax(np.abs(implied_accels)))

    ld = controller.lookahead_distance(ego_speed)
    target_pt, seg_idx = controller.find_lookahead_point(pts, ld)
    desired_speed = controller.target_speed(pts, seg_idx)
    pt_norm = math.hypot(float(target_pt[0]), float(target_pt[1]))
    if pt_norm < 1e-9:
        raw_steering = 0.0
    else:
        alpha = math.atan2(float(target_pt[1]), float(target_pt[0]))
        raw_steering = math.atan2(2.0 * controller.config.wheelbase_m * math.sin(alpha), pt_norm)

    return {
        "wp_x10_m": float(pts[-1, 0]),
        "wp_y1_m": float(pts[0, 1]),
        "wp_y3_m": float(pts[min(2, len(pts) - 1), 1]),
        "wp_y4_m": float(pts[min(3, len(pts) - 1), 1]),
        "wp_y10_m": float(pts[-1, 1]),
        "v_wp0_mps": float(chord_speeds[0]),
        "v_wp2_mps": float(chord_speeds[min(2, len(chord_speeds) - 1)]),
        "v_wp9_mps": float(chord_speeds[-1]),
        "dv_horizon_mps": float(chord_speeds[-1] - ego_speed),
        "dv_internal_mps": float(chord_speeds[-1] - chord_speeds[0]),
        "lookahead_m": float(ld),
        "lookahead_seg": int(seg_idx),
        "lookahead_x_m": float(target_pt[0]),
        "lookahead_y_m": float(target_pt[1]),
        "desired_speed_mps": float(desired_speed),
        "speed_error_mps": float(desired_speed - ego_speed),
        "raw_steering_rad": float(raw_steering),
        "a0_mps2": float(implied_accels[0]),
        "worst_accel_mps2": float(implied_accels[worst_idx]),
        "max_abs_accel_mps2": float(abs(implied_accels[worst_idx])),
        "worst_accel_idx": worst_idx,
        "max_chord_speed_mps": float(chord_speeds.max()),
        "max_abs_dy_m": float(np.abs(steps_xy[:, 1]).max()),
        "min_dx_m": float(steps_xy[:, 0].min()),
    }


@dataclass(frozen=True)
class EpisodeDiagnostic:
    """Full step-by-step and summary diagnostic record for one closed-loop episode."""

    training_seed: int
    env_seed: int
    mode: str
    validator_summary: dict[str, Any]
    episode_metrics: dict[str, Any]
    steps: list[dict[str, Any]]


def trace_language_episode(
    config: Config,
    checkpoint: Mapping[str, Any],
    model: nn.Module,
    normalizer: Normalizer,
    *,
    training_seed: int,
    env_seed: int,
    mode: str = "correct",
    instruction_text: str | None = None,
    hook: RolloutHook | None = None,
    step_observer: StepObserver | None = None,
) -> EpisodeDiagnostic:
    """Run one closed-loop episode via evaluate_episode and record all 5 diagnostic stages."""
    closed = config["closed_loop"]
    normal = config["traffic_envs"]["normal"]
    env_settings = {
        **normal["config"],
        "action": config["learned_action"],
        "duration": closed["duration_s"],
    }
    tokenizer = WordTokenizer.from_dict(checkpoint["tokenizer"])
    annotation = checkpoint["run_config"]["language"]["annotations"]
    phrases = annotation["paraphrases"]["held_out"]
    validator_config = ValidatorConfig(**annotation["validator"])
    validator = InstructionValidator(tokenizer, validator_config)

    seed_start = config["evaluation"]["seed_start"]
    draw_seed = config["ablation_seed"] + env_seed
    if instruction_text is not None:

        def source(env: AbstractEnv, text: str = instruction_text) -> str:
            del env
            return text
    else:
        source = partial(
            select_feasible_request,
            preferred=(env_seed - seed_start) % len(Instruction),
            pools=phrases,
            validator=validator,
            seed=draw_seed,
        )
    rollout = InstructionRollout(
        source,
        validator,
        phrases,
        mode=mode,
        seed=draw_seed,
        response_steps=closed["response_steps"],
        speed_delta_mps=closed["speed_delta_mps"],
    )
    tracing_source = TracingInstructionSource(rollout, tokenizer)
    controller = PurePursuitController.from_config(config)
    safety_config = SafetyConfig.from_mapping(config)
    step_rows: list[dict[str, Any]] = []

    def on_step(telemetry: StepTelemetry) -> None:
        inp = tracing_source.inputs_by_step.get(telemetry.step)
        row: dict[str, Any] = {
            "training_seed": training_seed,
            "env_seed": env_seed,
            "mode": mode,
            "step": telemetry.step,
            "pre_speed_mps": telemetry.pre_ego.speed,
            "post_speed_mps": telemetry.post_ego.speed,
            "pre_lane": telemetry.pre_ego.lane,
            "post_lane": telemetry.post_ego.lane,
            "pre_lane_offset_m": telemetry.pre_ego.lane_offset_m,
            "post_lane_offset_m": telemetry.post_ego.lane_offset_m,
            "pre_heading_rad": telemetry.pre_ego.heading_rad,
            "post_heading_rad": telemetry.post_ego.heading_rad,
            "in_response_window": inp.in_response_window if inp is not None else False,
            "elapsed_before": inp.elapsed_before if inp is not None else None,
            "predictor_input_decoded": inp.decoded_tokens if inp is not None else None,
            "predictor_mask_sum": inp.mask_sum if inp is not None else None,
            "predictor_ego_speed": inp.ego_speed_input if inp is not None else None,
            "safety_reason": telemetry.safety_reason,
            "safety_fallback": telemetry.safety_reason not in (None, "OK", "WARMUP"),
            "cmd_accel_mps2": telemetry.command.acceleration,
            "cmd_steering_rad": telemetry.command.steering,
            "applied_accel_mps2": telemetry.recorded.acceleration,
            "applied_steering_rad": telemetry.recorded.steering,
            "lane_changed": telemetry.recorded.lane_changed,
            "off_road": telemetry.recorded.off_road,
            "crashed": telemetry.post_ego.crashed,
            "terminated": telemetry.terminated,
            "truncated": telemetry.truncated,
            "followed_so_far": rollout.followed,
        }
        if telemetry.waypoints is not None:
            row.update(
                analyze_waypoints(
                    telemetry.waypoints,
                    telemetry.pre_ego.speed,
                    controller,
                    safety_config,
                )
            )
        else:
            for key in (
                "wp_x10_m",
                "wp_y1_m",
                "wp_y3_m",
                "wp_y4_m",
                "wp_y10_m",
                "v_wp0_mps",
                "v_wp2_mps",
                "v_wp9_mps",
                "dv_horizon_mps",
                "dv_internal_mps",
                "lookahead_m",
                "lookahead_seg",
                "lookahead_x_m",
                "lookahead_y_m",
                "desired_speed_mps",
                "speed_error_mps",
                "raw_steering_rad",
                "a0_mps2",
                "worst_accel_mps2",
                "max_abs_accel_mps2",
                "worst_accel_idx",
                "max_chord_speed_mps",
                "max_abs_dy_m",
                "min_dx_m",
            ):
                row[key] = None
        step_rows.append(row)
        if step_observer is not None:
            step_observer(telemetry)

    metrics = evaluate_episode(
        {**config, "env": {"id": normal["id"], "config": env_settings}},
        env_seed,
        (model, normalizer),
        instruction_source=tracing_source,
        hook=hook,
        step_observer=on_step,
    )
    decision = rollout.decision
    initial = rollout.initial
    validator_summary = {
        "issue_step": rollout.issue_step,
        "requested_text": rollout.request,
        "accepted": decision.accepted if decision is not None else False,
        "reason": decision.reason.value if decision is not None else None,
        "parsed_instruction": (
            decision.parsed_instruction.value
            if decision is not None and decision.parsed_instruction is not None
            else None
        ),
        "confidence": decision.confidence if decision is not None else None,
        "initial_lane": initial.lane_index if initial is not None else None,
        "initial_speed_mps": initial.speed_mps if initial is not None else None,
        "input_instruction": (
            rollout.input_instruction.value if rollout.input_instruction is not None else None
        ),
        "input_text": rollout.input_text,
        "validator_rejection_counts": {
            reason.value: int(count) for reason, count in validator.rejection_counts.items()
        },
    }
    return EpisodeDiagnostic(
        training_seed=training_seed,
        env_seed=env_seed,
        mode=mode,
        validator_summary=validator_summary,
        episode_metrics=metrics,
        steps=step_rows,
    )


def capture_t6_pixel_history(config: Config, env_seed: int) -> tuple[np.ndarray, float, int]:
    """Return the (K, W, H) pixel history available at the first inference step."""
    normal = config["traffic_envs"]["normal"]
    env_settings = {
        **normal["config"],
        "action": config["learned_action"],
        "duration": config["closed_loop"]["duration_s"],
    }
    history_frames = config["sequence"]["history_frames"]
    with gym.make(normal["id"], config=env_settings) as wrapped:
        env = wrapped.unwrapped
        wrapped.reset(seed=env_seed)
        if not isinstance(env.action_type, ContinuousAction):
            raise ValueError("Learned policy requires ContinuousAction")
        idle = to_env_action(0.0, 0.0, env.action_type)
        frames: list[np.ndarray] = []
        for step in range(1, history_frames + 1):
            obs, _, terminated, truncated, _ = wrapped.step(idle)
            if terminated or truncated or env.vehicle.crashed:
                raise ValueError(
                    f"Episode seed {env_seed} ended at warmup step {step} before first inference"
                )
            frames.append(latest_pixel_frame(obs))
        stacked = np.stack(frames)
        pixel_hist = build_pixel_history(stacked, t=len(stacked) - 1, history_frames=history_frames)
        return pixel_hist, float(env.vehicle.speed), int(env.vehicle.lane_index[2])


@torch.inference_mode()
def probe_counterfactual_t6(
    config: Config,
    checkpoint: Mapping[str, Any],
    model: nn.Module,
    normalizer: Normalizer,
    pixel_history: np.ndarray,
    *,
    training_seed: int,
    env_seed: int,
    ego_speeds: Sequence[float] = (25.0,),
    instructions: Sequence[Instruction | None] = (*Instruction, None),
) -> list[dict[str, Any]]:
    """Evaluate a checkpoint on a fixed pixel history across counterfactual instructions/speeds."""
    tokenizer = WordTokenizer.from_dict(checkpoint["tokenizer"])
    phrases = checkpoint["run_config"]["language"]["annotations"]["paraphrases"]["held_out"]
    controller = PurePursuitController.from_config(config)
    safety_config = SafetyConfig.from_mapping(config)
    pixels_t = torch.from_numpy(pixel_history).unsqueeze(0)
    rows: list[dict[str, Any]] = []

    for inst in instructions:
        text = phrases[inst][0] if inst is not None else ""
        ids, mask = tokenizer.encode(text)
        ids_t = torch.from_numpy(ids)[None, :]
        mask_t = torch.from_numpy(mask)[None, :]
        decoded = tokenizer.decode(ids)
        for speed in ego_speeds:
            batch = {
                "pixels": pixels_t,
                "ego_speed": torch.tensor([[float(speed)]], dtype=torch.float32),
                "instr_tokens": ids_t,
                "instr_mask": mask_t,
            }
            waypoints = normalizer.denormalize_target(model(batch))[0].numpy()
            analysis = analyze_waypoints(waypoints, float(speed), controller, safety_config)
            controller.reset()
            cmd = controller.step(waypoints, float(speed))
            rows.append(
                {
                    "training_seed": training_seed,
                    "env_seed": env_seed,
                    "instruction": inst.value if inst is not None else "EMPTY",
                    "decoded_tokens": decoded,
                    "ego_speed_mps": float(speed),
                    "would_reject_accel": analysis["max_abs_accel_mps2"]
                    > safety_config.max_accel_mps2,
                    "ctrl_accel_mps2": cmd.acceleration,
                    "ctrl_steering_rad": cmd.steering,
                    **analysis,
                }
            )
    return rows


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() == "true"


def summarize_episodes_csv(path: Path) -> list[dict[str, Any]]:
    """Aggregate closed-loop episode metrics by (training_seed, mode, requested_instruction)."""
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))

    grouped: dict[tuple[int, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        key = (
            int(row["training_seed"]),
            row["mode"],
            row["requested_instruction"],
        )
        grouped[key].append(row)

    summary: list[dict[str, Any]] = []
    for (train_seed, mode, req), items in sorted(grouped.items()):
        n = len(items)
        accepted = sum(_as_bool(r["instruction_accepted"]) for r in items)
        followed = sum(_as_bool(r["followed"]) for r in items)
        crashed = sum(_as_bool(r["crashed"]) for r in items)
        off_road_eps = sum(int(r["off_road_steps"]) > 0 for r in items)
        lc_eps = sum(int(r["lane_changes"]) > 0 for r in items)
        total_lc = sum(int(r["lane_changes"]) for r in items)
        checks = sum(int(r["safety_checks"]) for r in items)
        rejections = sum(int(r["rejections"]) for r in items)
        rej_accel = sum(int(r["reject_INFEASIBLE_ACCEL"]) for r in items)
        rej_at_issue = sum(
            bool(r["first_rejection_step"])
            and bool(r["instruction_step"])
            and int(r["first_rejection_step"]) == int(r["instruction_step"])
            for r in items
        )
        final_speeds = [float(r["final_speed_mps"]) for r in items]
        summary.append(
            {
                "training_seed": train_seed,
                "mode": mode,
                "requested_instruction": req,
                "episodes": n,
                "accepted": accepted,
                "validator_rejected": n - accepted,
                "followed": followed,
                "follow_rate": followed / accepted if accepted else 0.0,
                "crashed": crashed,
                "crash_rate": crashed / n if n else 0.0,
                "off_road_episodes": off_road_eps,
                "lane_change_episodes": lc_eps,
                "total_lane_changes": total_lc,
                "safety_checks": checks,
                "safety_rejections": rejections,
                "safety_rejection_rate": rejections / checks if checks else 0.0,
                "reject_INFEASIBLE_ACCEL": rej_accel,
                "first_rej_at_issue_step": rej_at_issue,
                "mean_final_speed_mps": float(np.mean(final_speeds)) if final_speeds else 0.0,
                "min_final_speed_mps": float(np.min(final_speeds)) if final_speeds else 0.0,
                "max_final_speed_mps": float(np.max(final_speeds)) if final_speeds else 0.0,
            }
        )
    return summary


def summarize_train_split_geometry(
    dataset_dir: Path, *, dt: float = 0.2, lane_width_m: float = 4.0
) -> dict[str, Any]:
    """Summarize exact anchor speed support and target trajectory geometry of the train split."""
    split_path = dataset_dir / "splits" / "split.json"
    split_sha256 = compute_file_sha256(split_path)
    with np.load(dataset_dir / "language" / "train.npz", allow_pickle=False) as la:
        ep_ids = la["episode_id"]
        ts = la["t"]
        labels = la["instruction"]

    ep_data: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for ep in np.unique(ep_ids):
        with np.load(dataset_dir / f"episode_{int(ep):06d}.npz", allow_pickle=False) as f:
            ep_data[int(ep)] = (f["ego"].copy(), f["ego_lane_index"].copy())

    n = len(labels)
    anchor_speed = np.empty(n, dtype=np.float64)
    anchor_lane = np.empty(n, dtype=np.int64)
    anchor_hdg = np.empty(n, dtype=np.float64)
    anchor_lat = np.empty(n, dtype=np.float64)
    target_xy = np.empty((n, 10, 2), dtype=np.float64)
    cross_k = np.zeros(n, dtype=np.int64)

    for i in range(n):
        ego, lanes = ep_data[int(ep_ids[i])]
        t = int(ts[i])
        pos0 = ego[t, :2]
        hdg0 = float(ego[t, 2])
        l0 = int(lanes[t])
        anchor_speed[i] = float(ego[t, 3])
        anchor_hdg[i] = hdg0
        anchor_lane[i] = l0
        anchor_lat[i] = float(pos0[1]) - lane_width_m * l0
        target_xy[i] = world_to_ego(ego[t + 1 : t + 11, :2], pos0, hdg0)
        for k in range(1, 11):
            if int(lanes[t + k]) != l0:
                cross_k[i] = k
                break

    by_instruction: dict[str, Any] = {}
    for inst in Instruction:
        idx = np.where(labels == inst.value)[0]
        v0 = anchor_speed[idx]
        xy = target_xy[idx]
        steps_xy = np.diff(xy, axis=1, prepend=np.zeros((len(idx), 1, 2)))
        speeds = np.hypot(steps_xy[:, :, 0], steps_xy[:, :, 1]) / dt
        entry: dict[str, Any] = {
            "count": int(len(idx)),
            "fraction": float(len(idx) / n),
            "anchor_speed": {
                "mean": float(v0.mean()),
                "std": float(v0.std()),
                "min": float(v0.min()),
                "p50": float(np.percentile(v0, 50)),
                "p95": float(np.percentile(v0, 95)),
                "p99": float(np.percentile(v0, 99)),
                "max": float(v0.max()),
                "count_ge_24_0": int((v0 >= 24.0).sum()),
                "count_ge_24_5": int((v0 >= 24.5).sum()),
                "count_ge_24_9": int((v0 >= 24.9).sum()),
            },
            "mean_y_m": [float(v) for v in xy[:, :, 1].mean(axis=0)],
            "median_y_m": [float(v) for v in np.median(xy[:, :, 1], axis=0)],
            "mean_chord_speed_mps": [float(v) for v in speeds.mean(axis=0)],
            "mean_dv_mps": [float(v) for v in (speeds - v0[:, None]).mean(axis=0)],
        }
        if inst in (Instruction.LANE_LEFT, Instruction.LANE_RIGHT):
            centered = (np.abs(anchor_lat[idx]) < 0.1) & (np.abs(anchor_hdg[idx]) < 0.01)
            entry["centered_straight_count"] = int(centered.sum())
            if centered.any():
                entry["centered_mean_y_m"] = [float(v) for v in xy[centered, :, 1].mean(axis=0)]
                entry["centered_median_y_m"] = [
                    float(v) for v in np.median(xy[centered, :, 1], axis=0)
                ]
                ck_c = cross_k[idx[centered]]
                entry["centered_first_crossing_step"] = {
                    str(k): int((ck_c == k).sum()) for k in range(1, 11)
                }
        by_instruction[inst.value] = entry

    return {
        "dataset_dir": str(dataset_dir),
        "split_file_sha256": split_sha256,
        "total_windows": int(n),
        "by_instruction": by_instruction,
    }
