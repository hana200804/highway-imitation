"""Run a paired Phase 10 pixel+language closed-loop demo (correct vs. empty instruction)."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from math import ceil
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import torch
from highway_env.envs.common.abstract import AbstractEnv
from highway_env.vehicle.kinematics import Vehicle
from matplotlib import patches, transforms
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from hwil.config import Config, load_inherited_config
from hwil.dataset import Normalizer, compute_file_sha256
from hwil.eval import EgoSnapshot, StepTelemetry, evaluate_episode, load_eval_config
from hwil.language import (
    EgoState,
    Instruction,
    InstructionValidator,
    Scene,
    ValidatorConfig,
    WordTokenizer,
)
from hwil.language_eval import InstructionRollout
from hwil.maneuver_diagnostics import TracingInstructionSource, select_feasible_request
from hwil.replay_plot import (
    WINDOW_AHEAD_M,
    WINDOW_BEHIND_M,
    WINDOW_HEIGHT_M,
    VehicleBox,
    save_gif,
)
from hwil.safety import SafetyReason
from hwil.train import load_checkpoint
from hwil.transforms import ego_to_world

_REPO = Path(__file__).resolve().parents[1]
DEFAULT_DRIVE_BACKUP_ROOT = Path("/content/drive/MyDrive/hwil-phase10-backup")
DEFAULT_CHECKPOINT_REL_PATH = Path(
    "hwil-phase10/runs/phase10-language-v2-canonical/pixels_speed_language_v2-pixels/seed0/best.pt"
)
DEFAULT_EVAL_CONFIG = _REPO / "configs" / "eval_language_pixels_v2.yaml"
DEFAULT_SCENARIO_SEED = 100001

_SAFETY_COLORS: dict[str, str] = {
    "WARMUP": "#94a3b8",
    SafetyReason.OK.value: "#16a34a",
    SafetyReason.INFEASIBLE_ACCEL.value: "#dc2626",
    SafetyReason.INFEASIBLE_SPEED.value: "#ea580c",
    SafetyReason.INFEASIBLE_LATERAL_JUMP.value: "#9333ea",
    SafetyReason.BACKWARDS.value: "#b91c1c",
    SafetyReason.STALE_OBSERVATION.value: "#d97706",
    SafetyReason.NAN_OR_INF.value: "#7f1d1d",
    SafetyReason.BAD_SHAPE.value: "#be123c",
}


@dataclass(frozen=True)
class SceneFrame:
    """Lightweight pre-step road snapshot captured without deep-copying pygame viewers."""

    lane_centers_y: tuple[float, ...]
    lane_width_m: float
    ego: VehicleBox
    neighbors: tuple[VehicleBox, ...]


@dataclass(frozen=True)
class StepRecord:
    """Per-step closed-loop record combining StepTelemetry, instruction input, and scene."""

    step: int
    time_s: float
    pre_ego: EgoSnapshot
    post_ego: EgoSnapshot
    waypoints: np.ndarray | None
    safety_reason: str
    safety_fallback: bool
    command_accel: float
    command_steer: float
    off_road: bool
    lane_changed: bool
    terminated: bool
    truncated: bool
    decoded_input: str | None
    in_response_window: bool
    scene: SceneFrame | None = None


@dataclass(frozen=True)
class EpisodeRun:
    """Summary and step-by-step trace for one paired evaluation rollout."""

    mode: str
    env_seed: int
    horizon: int
    dt: float
    requested_text: str | None
    requested_instruction: str | None
    input_text: str | None
    input_instruction: str | None
    canonical_decoded: str | None
    validator_accepted: bool
    validator_reason: str | None
    issue_step: int | None
    metrics: dict[str, Any]
    steps: list[StepRecord]


class _SceneRecorder:
    """Read-only RolloutHook that records lightweight VehicleBox poses before each step."""

    def __init__(self) -> None:
        self.frames: list[SceneFrame] = []

    def start(self, env: AbstractEnv, seed: int) -> None:
        del env, seed
        self.frames.clear()

    def action(self, env: AbstractEnv, action: np.ndarray) -> np.ndarray:
        ego = env.vehicle
        lane_indices = env.road.network.all_side_lanes(ego.lane_index)
        lanes = [env.road.network.get_lane(idx) for idx in lane_indices]
        lane_centers = tuple(float(lane.start[1]) for lane in lanes)
        lane_width = float(lanes[0].width) if lanes else 4.0

        x_min = float(ego.position[0]) - WINDOW_BEHIND_M - Vehicle.LENGTH
        x_max = float(ego.position[0]) + WINDOW_AHEAD_M + Vehicle.LENGTH
        neighbors = tuple(
            VehicleBox(
                x=float(other.position[0]),
                y=float(other.position[1]),
                heading=float(other.heading),
                speed=float(other.speed),
                length=other.LENGTH,
                width=other.WIDTH,
                crashed=bool(other.crashed),
            )
            for other in env.road.vehicles
            if other is not ego and x_min <= float(other.position[0]) <= x_max
        )
        self.frames.append(
            SceneFrame(
                lane_centers_y=lane_centers,
                lane_width_m=lane_width,
                ego=VehicleBox(
                    x=float(ego.position[0]),
                    y=float(ego.position[1]),
                    heading=float(ego.heading),
                    speed=float(ego.speed),
                    length=ego.LENGTH,
                    width=ego.WIDTH,
                    crashed=bool(ego.crashed),
                ),
                neighbors=neighbors,
            )
        )
        return action

    def finish(self, *, terminated: bool, truncated: bool) -> None:
        del terminated, truncated


def resolve_checkpoint_path(
    checkpoint_path: str | Path,
    *,
    backup_root: Path = DEFAULT_DRIVE_BACKUP_ROOT,
) -> Path:
    """Resolve a local or mounted Google Drive checkpoint path and reject remote URLs."""
    raw = str(checkpoint_path).strip()
    if not raw:
        raise ValueError("Checkpoint path must not be empty.")
    parsed = urlparse(raw)
    if parsed.scheme in {"http", "https", "ftp", "ftps", "s3", "gs"} or "://" in raw:
        raise ValueError(
            "Remote URL downloads are disabled; provide a local or mounted Google Drive path."
        )
    candidate = Path(raw)
    resolved = candidate if candidate.is_absolute() else backup_root / candidate
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Checkpoint file not found: {resolved}. "
            "Mount Google Drive and verify your EXP-24 path under MyDrive/hwil-phase10-backup."
        )
    return resolved.resolve()


def validate_phase10_checkpoint(checkpoint: Mapping[str, Any]) -> dict[str, Any]:
    """Verify that a loaded checkpoint is a Phase 10 pixel+speed+language checkpoint."""
    model_cfg = checkpoint.get("model_config", {}).get("model", {})
    if model_cfg.get("type") != "pixels_speed" or not model_cfg.get("language"):
        raise ValueError(
            "Expected a Phase 10 pixels_speed language checkpoint "
            f"(got type={model_cfg.get('type')!r}, language={model_cfg.get('language')!r})."
        )
    for required_key in ("tokenizer", "normalization_stats", "run_config"):
        if required_key not in checkpoint:
            raise ValueError(f"Checkpoint is missing required field: {required_key!r}")
    tokenizer_payload = checkpoint["tokenizer"]
    tokenizer_version = tokenizer_payload.get("version")
    run_cfg = checkpoint["run_config"]
    git_info = checkpoint.get("git", {})
    return {
        "model_class": checkpoint.get("model_class", "PixelPolicy"),
        "data_version": checkpoint.get("data_version"),
        "training_seed": run_cfg.get("seed"),
        "best_epoch": checkpoint.get("best_epoch"),
        "git_commit": git_info.get("commit") if isinstance(git_info, Mapping) else None,
        "tokenizer_version": tokenizer_version,
        "is_canonical_tokenizer": tokenizer_version == WordTokenizer.CANONICAL_VERSION,
    }


def run_single_episode(
    config: Config,
    checkpoint: Mapping[str, Any],
    model: torch.nn.Module,
    normalizer: Normalizer,
    *,
    env_seed: int,
    mode: str,
    instruction_text: str | None = None,
) -> EpisodeRun:
    """Run one closed-loop episode via hwil.eval.evaluate_episode with StepObserver telemetry."""
    if mode not in {"correct", "empty"}:
        raise ValueError(f"Expected mode 'correct' or 'empty', got {mode!r}")

    closed = config["closed_loop"]
    normal = config["traffic_envs"]["normal"]
    env_settings = {
        **normal["config"],
        "action": config["learned_action"],
        "duration": closed["duration_s"],
    }
    dt = float(config["sequence"]["dt"])
    horizon = ceil(env_settings["duration"] * env_settings["policy_frequency"])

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
    recorder = _SceneRecorder()
    steps: list[StepRecord] = []

    def on_step(telemetry: StepTelemetry) -> None:
        inp = tracing_source.inputs_by_step.get(telemetry.step)
        reason = telemetry.safety_reason or "UNKNOWN"
        scene = (
            recorder.frames[telemetry.step - 1] if telemetry.step <= len(recorder.frames) else None
        )
        steps.append(
            StepRecord(
                step=telemetry.step,
                time_s=telemetry.step * dt,
                pre_ego=telemetry.pre_ego,
                post_ego=telemetry.post_ego,
                waypoints=telemetry.waypoints.copy() if telemetry.waypoints is not None else None,
                safety_reason=reason,
                safety_fallback=reason not in ("OK", "WARMUP"),
                command_accel=telemetry.command.acceleration,
                command_steer=telemetry.command.steering,
                off_road=telemetry.recorded.off_road,
                lane_changed=telemetry.recorded.lane_changed,
                terminated=telemetry.terminated,
                truncated=telemetry.truncated,
                decoded_input=inp.decoded_tokens if inp is not None else None,
                in_response_window=inp.in_response_window if inp is not None else False,
                scene=scene,
            )
        )

    metrics = evaluate_episode(
        {**config, "env": {"id": normal["id"], "config": env_settings}},
        env_seed,
        (model, normalizer),
        instruction_source=tracing_source,
        hook=recorder,
        step_observer=on_step,
    )

    decision = rollout.decision
    issue_record = (
        tracing_source.inputs_by_step.get(rollout.issue_step)
        if rollout.issue_step is not None
        else None
    )
    return EpisodeRun(
        mode=mode,
        env_seed=env_seed,
        horizon=horizon,
        dt=dt,
        requested_text=rollout.request,
        requested_instruction=(
            decision.parsed_instruction.value
            if decision is not None and decision.parsed_instruction is not None
            else None
        ),
        input_text=rollout.input_text,
        input_instruction=(
            rollout.input_instruction.value if rollout.input_instruction is not None else None
        ),
        canonical_decoded=issue_record.decoded_tokens if issue_record is not None else None,
        validator_accepted=bool(decision is not None and decision.accepted),
        validator_reason=decision.reason.value if decision is not None else None,
        issue_step=rollout.issue_step,
        metrics=metrics,
        steps=steps,
    )


def run_paired_comparison(
    config: Config,
    checkpoint: Mapping[str, Any],
    model: torch.nn.Module,
    normalizer: Normalizer,
    *,
    env_seed: int,
    instruction_text: str | None = None,
) -> tuple[EpisodeRun, EpisodeRun]:
    """Run the same scenario seed twice: once with correct instruction, once with empty."""
    correct_run = run_single_episode(
        config,
        checkpoint,
        model,
        normalizer,
        env_seed=env_seed,
        mode="correct",
        instruction_text=instruction_text,
    )
    empty_run = run_single_episode(
        config,
        checkpoint,
        model,
        normalizer,
        env_seed=env_seed,
        mode="empty",
        instruction_text=instruction_text,
    )
    return correct_run, empty_run


def fallback_reason_counts(run: EpisodeRun) -> dict[str, int]:
    """Count per-step SafetyLayer fallback reasons (excluding OK and WARMUP)."""
    counts = Counter(step.safety_reason for step in run.steps if step.safety_fallback)
    return dict(sorted(counts.items()))


def select_waypoint_steps(run: EpisodeRun) -> list[StepRecord]:
    """Pick up to two informative predicted steps (issue step and mid-response step)."""
    predicted = [step for step in run.steps if step.waypoints is not None]
    if not predicted:
        return []
    first = next(
        (step for step in predicted if run.issue_step is not None and step.step == run.issue_step),
        predicted[0],
    )
    in_window = [step for step in predicted if step.in_response_window and step.step != first.step]
    if in_window:
        second = in_window[len(in_window) // 2]
        return [first, second]
    if len(predicted) > 1:
        return [first, predicted[-1]]
    return [first]


def format_outcome_summary(correct_run: EpisodeRun, empty_run: EpisodeRun) -> str:
    """Format a side-by-side outcome summary table for the paired scenario."""

    def _bool_label(value: Any, *, yes: str = "YES", no: str = "NO") -> str:
        if value is None:
            return "N/A"
        return yes if bool(value) else no

    def _reasons_str(run: EpisodeRun) -> str:
        counts = fallback_reason_counts(run)
        return ", ".join(f"{k}={v}" for k, v in counts.items()) if counts else "none"

    rows = [
        ("Scenario seed", str(correct_run.env_seed), str(empty_run.env_seed)),
        ("Requested phrase", repr(correct_run.requested_text), repr(empty_run.requested_text)),
        (
            "Requested class",
            str(correct_run.requested_instruction),
            str(empty_run.requested_instruction),
        ),
        (
            "Validator decision",
            f"{correct_run.validator_accepted} ({correct_run.validator_reason})",
            f"{empty_run.validator_accepted} ({empty_run.validator_reason})",
        ),
        (
            "Model input (canonical)",
            repr(correct_run.canonical_decoded),
            repr(empty_run.canonical_decoded),
        ),
        (
            "Maneuver completed",
            _bool_label(correct_run.metrics.get("followed")),
            _bool_label(empty_run.metrics.get("followed")),
        ),
        (
            "Collision (crashed)",
            _bool_label(correct_run.metrics.get("crashed")),
            _bool_label(empty_run.metrics.get("crashed")),
        ),
        (
            "Steps survived",
            f"{correct_run.metrics['steps_survived']}/{correct_run.horizon}",
            f"{empty_run.metrics['steps_survived']}/{empty_run.horizon}",
        ),
        (
            "Lane changes",
            str(correct_run.metrics["lane_changes"]),
            str(empty_run.metrics["lane_changes"]),
        ),
        (
            "Off-road steps",
            str(correct_run.metrics["off_road_steps"]),
            str(empty_run.metrics["off_road_steps"]),
        ),
        (
            "Distance (m)",
            f"{correct_run.metrics['distance_m']:.2f}",
            f"{empty_run.metrics['distance_m']:.2f}",
        ),
        (
            "Final speed (m/s)",
            f"{correct_run.metrics['final_speed_mps']:.2f}",
            f"{empty_run.metrics['final_speed_mps']:.2f}",
        ),
        (
            "Final lane",
            str(correct_run.metrics["final_lane"]),
            str(empty_run.metrics["final_lane"]),
        ),
        (
            "Safety fallbacks / checks",
            f"{correct_run.metrics['fallback_count']}/{correct_run.metrics['safety_checks']}",
            f"{empty_run.metrics['fallback_count']}/{empty_run.metrics['safety_checks']}",
        ),
        ("Fallback reasons", _reasons_str(correct_run), _reasons_str(empty_run)),
    ]
    col1 = max(len("Metric"), *(len(r[0]) for r in rows))
    col2 = max(len("Correct instruction"), *(len(r[1]) for r in rows))
    col3 = max(len("Empty instruction"), *(len(r[2]) for r in rows))
    header = f"{'Metric':<{col1}} | {'Correct instruction':<{col2}} | {'Empty instruction':<{col3}}"
    divider = f"{'-' * col1}-+-{'-' * col2}-+-{'-' * col3}"
    lines = [header, divider]
    lines.extend(f"{a:<{col1}} | {b:<{col2}} | {c:<{col3}}" for a, b, c in rows)
    return "\n".join(lines)


def format_step_safety_table(correct_run: EpisodeRun, empty_run: EpisodeRun) -> str:
    """Format a compact per-step table of SafetyLayer reasons, speed, lane, and horizon y."""
    max_len = max(len(correct_run.steps), len(empty_run.steps))
    lines = [
        "Step |  t(s) | Correct: Safety / v(m/s) / L / wp_y10 "
        "| Empty: Safety / v(m/s) / L / wp_y10",
        "-----+-------+-----------------------------------------"
        "+--------------------------------------",
    ]

    def _fmt_step(step: StepRecord | None) -> str:
        if step is None:
            return "(ended)"
        wp_y10 = f"{step.waypoints[-1, 1]:+.2f}m" if step.waypoints is not None else "n/a"
        flag = "*" if step.safety_fallback else " "
        return (
            f"{flag}{step.safety_reason:<16} {step.post_ego.speed:5.1f} "
            f"L{step.post_ego.lane} {wp_y10:>7}"
        )

    for idx in range(max_len):
        c_step = correct_run.steps[idx] if idx < len(correct_run.steps) else None
        e_step = empty_run.steps[idx] if idx < len(empty_run.steps) else None
        ref = c_step or e_step
        assert ref is not None
        lines.append(
            f"{ref.step:4d} | {ref.time_s:5.1f} | {_fmt_step(c_step):<39} | {_fmt_step(e_step)}"
        )
    return "\n".join(lines)


def show_parser_canonicalization(checkpoint: Mapping[str, Any]) -> str:
    """Demonstrate how the rule-based parser maps paraphrases and rejects unsupported text."""
    tokenizer = WordTokenizer.from_dict(checkpoint["tokenizer"])
    annotation = checkpoint["run_config"]["language"]["annotations"]
    validator = InstructionValidator(tokenizer, ValidatorConfig(**annotation["validator"]))
    ego = EgoState(lane_index=1, speed_mps=22.0)
    scene = Scene(lane_count=4, speed_limit_mps=30.0)

    samples: list[str] = []
    for label in (Instruction.LANE_LEFT, Instruction.SLOW_DOWN):
        held_out = annotation["paraphrases"]["held_out"][label.value]
        samples.extend(held_out[:2])
    samples.extend(["", "Teleport now"])

    lines = [f"Tokenizer version: {checkpoint['tokenizer']['version']}"]
    for text in samples:
        decision = validator.assess(text, ego, scene)
        ids, _ = tokenizer.encode(text)
        decoded = tokenizer.decode(ids)
        lines.append(
            f"  {text!r:30} -> accepted={decision.accepted!s:5} "
            f"reason={decision.reason.value:<12} canonical={decoded!r}"
        )
    return "\n".join(lines)


def _draw_vehicle(
    ax: Axes,
    box: VehicleBox,
    *,
    facecolor: str,
    edgecolor: str,
    linestyle: str = "-",
    alpha: float = 1.0,
    zorder: float = 4.0,
) -> None:
    rect = patches.Rectangle(
        (box.x - box.length / 2.0, box.y - box.width / 2.0),
        box.length,
        box.width,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.2,
        linestyle=linestyle,
        alpha=alpha,
        zorder=zorder,
    )
    rot = transforms.Affine2D().rotate_around(box.x, box.y, box.heading) + ax.transData
    rect.set_transform(rot)
    ax.add_patch(rect)
    nx = box.x + 0.34 * box.length * np.cos(box.heading)
    ny = box.y + 0.34 * box.length * np.sin(box.heading)
    ax.plot(
        [box.x, nx], [box.y, ny], color=edgecolor, linewidth=1.2, alpha=alpha, zorder=zorder + 1
    )


def _draw_replay_panel(
    ax: Axes,
    run: EpisodeRun,
    step_rec: StepRecord,
    *,
    title_prefix: str,
    ended_earlier: bool,
) -> None:
    ax.set_facecolor("#f8fafc")
    scene = step_rec.scene
    ego_x = scene.ego.x if scene is not None else step_rec.pre_ego.position_x
    ego_y = scene.ego.y if scene is not None else step_rec.pre_ego.position_y
    ego_hdg = scene.ego.heading if scene is not None else step_rec.pre_ego.heading_rad
    lane_centers = scene.lane_centers_y if scene is not None else (0.0, 4.0, 8.0, 12.0)
    lane_width = scene.lane_width_m if scene is not None else 4.0

    x_min = ego_x - WINDOW_BEHIND_M
    x_max = ego_x + WINDOW_AHEAD_M
    road_mid_y = 0.5 * (lane_centers[0] + lane_centers[-1]) if lane_centers else 6.0
    half_h = WINDOW_HEIGHT_M / 2.0
    y_center = float(np.clip(road_mid_y, ego_y - (half_h - 3.0), ego_y + (half_h - 3.0)))
    y_min, y_max = y_center - half_h, y_center + half_h

    if lane_centers:
        top_edge = lane_centers[0] - lane_width / 2.0
        bot_edge = lane_centers[-1] + lane_width / 2.0
        ax.add_patch(
            patches.Rectangle(
                (x_min, top_edge),
                WINDOW_BEHIND_M + WINDOW_AHEAD_M,
                bot_edge - top_edge,
                facecolor="#e2e8f0",
                edgecolor="none",
                zorder=1,
            )
        )
        ax.plot([x_min, x_max], [top_edge, top_edge], color="#334155", linewidth=1.6, zorder=2)
        ax.plot([x_min, x_max], [bot_edge, bot_edge], color="#334155", linewidth=1.6, zorder=2)
        dash_period, dash_len = 10.0, 4.5
        k_start, k_stop = int(np.floor(x_min / dash_period)), int(np.ceil(x_max / dash_period))
        for lane_idx, cy in enumerate(lane_centers):
            ax.text(
                x_min + 1.0,
                cy,
                f"L{lane_idx}",
                fontsize=7.5,
                color="#64748b",
                va="center",
                ha="left",
                zorder=2,
            )
            if lane_idx < len(lane_centers) - 1:
                div_y = cy + lane_width / 2.0
                for k in range(k_start, k_stop):
                    x0 = max(x_min, k * dash_period)
                    x1 = min(x_max, k * dash_period + dash_len)
                    if x1 > x0:
                        ax.plot([x0, x1], [div_y, div_y], color="#64748b", linewidth=1.1, zorder=2)

    if scene is not None:
        for nbr in scene.neighbors:
            fill, edge = ("#fca5a5", "#b91c1c") if nbr.crashed else ("#94a3b8", "#334155")
            _draw_vehicle(ax, nbr, facecolor=fill, edgecolor=edge, zorder=4)

    ego_box = (
        scene.ego
        if scene is not None
        else VehicleBox(
            x=ego_x,
            y=ego_y,
            heading=ego_hdg,
            speed=step_rec.pre_ego.speed,
            length=5.0,
            width=2.0,
            crashed=step_rec.post_ego.crashed,
        )
    )
    if step_rec.post_ego.crashed:
        ego_fill, ego_edge = "#ef4444", "#7f1d1d"
    elif step_rec.safety_fallback:
        ego_fill, ego_edge = "#f59e0b", "#78350f"
    elif step_rec.safety_reason == "WARMUP":
        ego_fill, ego_edge = "#64748b", "#1e293b"
    else:
        ego_fill, ego_edge = "#2563eb", "#1e3a8a"
    _draw_vehicle(ax, ego_box, facecolor=ego_fill, edgecolor=ego_edge, zorder=5)

    if step_rec.waypoints is not None:
        pred_world = ego_to_world(step_rec.waypoints, np.array([ego_x, ego_y]), ego_hdg)
        curve = np.vstack([np.array([[ego_x, ego_y]], dtype=np.float64), pred_world])
        if step_rec.safety_fallback:
            ax.plot(
                curve[:, 0],
                curve[:, 1],
                ":x",
                color="#be123c",
                markersize=4.5,
                linewidth=1.7,
                zorder=7,
                label="Predicted waypoints (rejected)",
            )
        else:
            ax.plot(
                curve[:, 0],
                curve[:, 1],
                "-o",
                color="#ea580c",
                markersize=3.5,
                linewidth=1.7,
                zorder=7,
                label="Predicted waypoints (accepted)",
            )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_max, y_min)
    ax.set_xlabel("World x [m]", fontsize=8)
    ax.set_ylabel("y [m]", fontsize=8)
    ax.tick_params(labelsize=7.5)
    if step_rec.waypoints is not None:
        ax.legend(loc="lower right", fontsize=7.2, framealpha=0.9)

    if step_rec.safety_reason == "WARMUP":
        badge_text, badge_bg, badge_fg = "WARMUP", "#e2e8f0", "#334155"
    elif not step_rec.safety_fallback:
        badge_text, badge_bg, badge_fg = f"SAFETY: {step_rec.safety_reason}", "#dcfce7", "#166534"
    else:
        badge_text, badge_bg, badge_fg = (
            f"FALLBACK: {step_rec.safety_reason}",
            "#fee2e2",
            "#991b1b",
        )

    status_tags: list[str] = []
    if ended_earlier:
        status_tags.append(f"ENDED @ step {step_rec.step}")
    if step_rec.post_ego.crashed:
        status_tags.append("CRASHED")
    elif step_rec.off_road:
        status_tags.append("OFF-ROAD")
    if step_rec.step == run.steps[-1].step:
        followed = run.metrics.get("followed")
        if followed is True:
            status_tags.append("FOLLOWED")
        elif followed is False:
            status_tags.append("NOT FOLLOWED")

    input_desc = step_rec.decoded_input if step_rec.decoded_input is not None else "(warmup)"
    title_line1 = (
        f"{title_prefix} | step {step_rec.step:2d}/{run.horizon} (t={step_rec.time_s:3.1f}s) "
        f"| input={input_desc!r}"
    )
    title_line2 = (
        f"v={step_rec.pre_ego.speed:.1f}->{step_rec.post_ego.speed:.1f} m/s | "
        f"lane L{step_rec.pre_ego.lane}->L{step_rec.post_ego.lane} | "
        f"cmd=(a={step_rec.command_accel:+.2f}, d={step_rec.command_steer:+.3f})"
    )
    if status_tags:
        title_line2 = f"{title_line2} | {' · '.join(status_tags)}"
    ax.set_title(f"{title_line1}\n{title_line2}", fontsize=8.0, loc="left", family="monospace")
    ax.text(
        0.99,
        0.95,
        badge_text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.6,
        fontweight="bold",
        family="monospace",
        color=badge_fg,
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": badge_bg,
            "edgecolor": badge_fg,
            "lw": 0.8,
        },
        zorder=9,
    )


def render_side_by_side_frame(
    correct_run: EpisodeRun, empty_run: EpisodeRun, frame_index: int
) -> np.ndarray:
    """Render one synchronized side-by-side RGB uint8 frame for correct vs. empty."""
    if not correct_run.steps or not empty_run.steps:
        raise ValueError("Both runs must contain at least one step to render replay frames.")
    c_idx = min(frame_index, len(correct_run.steps) - 1)
    e_idx = min(frame_index, len(empty_run.steps) - 1)
    c_step = correct_run.steps[c_idx]
    e_step = empty_run.steps[e_idx]

    fig = Figure(figsize=(12.0, 3.8), dpi=96, facecolor="#ffffff")
    canvas = FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.045, right=0.985, top=0.80, bottom=0.14, wspace=0.16)

    req_label = correct_run.requested_instruction or "N/A"
    fig.suptitle(
        f"Phase 10 (EXP-24) paired replay — seed {correct_run.env_seed} | "
        f"requested: {correct_run.requested_text!r} ({req_label})",
        fontsize=9.6,
        fontweight="bold",
        y=0.97,
    )
    _draw_replay_panel(
        axes[0],
        correct_run,
        c_step,
        title_prefix="Correct instruction",
        ended_earlier=frame_index >= len(correct_run.steps),
    )
    _draw_replay_panel(
        axes[1],
        empty_run,
        e_step,
        title_prefix="Empty instruction",
        ended_earlier=frame_index >= len(empty_run.steps),
    )

    canvas.draw()
    rgba = np.asarray(canvas.buffer_rgba())
    return rgba[:, :, :3].copy()


def render_side_by_side_gif(
    correct_run: EpisodeRun,
    empty_run: EpisodeRun,
    out_path: Path,
    *,
    fps: float = 5.0,
) -> int:
    """Render and save a synchronized side-by-side animated GIF via hwil.replay_plot.save_gif."""
    total_frames = max(len(correct_run.steps), len(empty_run.steps))
    frames = [render_side_by_side_frame(correct_run, empty_run, idx) for idx in range(total_frames)]
    save_gif(frames, out_path, fps=fps)
    return len(frames)


def save_diagnostics_figure(
    correct_run: EpisodeRun,
    empty_run: EpisodeRun,
    out_path: Path,
) -> None:
    """Save side-by-side ego-frame waypoints, SafetyLayer reasons, and lane/speed trajectories."""
    fig = Figure(figsize=(12.2, 8.6), dpi=130, facecolor="#ffffff")
    canvas = FigureCanvasAgg(fig)
    axes = fig.subplots(3, 2)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.07, hspace=0.45, wspace=0.22)

    req_label = correct_run.requested_instruction or "N/A"
    fig.suptitle(
        f"Phase 10 (EXP-24) side-by-side comparison — seed {correct_run.env_seed} "
        f"({correct_run.requested_text!r} -> {req_label})",
        fontsize=11.0,
        fontweight="bold",
    )

    runs = (
        ("Correct instruction", correct_run),
        ("Empty instruction", empty_run),
    )

    # Row 1: Ego-frame predicted waypoints (mirroring notebooks/demo_colab.py:show_replay).
    for col, (label, run) in enumerate(runs):
        ax = axes[0, col]
        ax.scatter(0.0, 0.0, marker="+", s=70, color="black", zorder=5, label="Ego at t")
        chosen = select_waypoint_steps(run)
        styles = (("#2563eb", "-o"), ("#ea580c", "--x"))
        if chosen:
            for (color, fmt), step_rec in zip(styles, chosen):
                assert step_rec.waypoints is not None
                xy = step_rec.waypoints
                status = (
                    f"FALLBACK:{step_rec.safety_reason}"
                    if step_rec.safety_fallback
                    else step_rec.safety_reason
                )
                ax.plot(
                    xy[:, 0],
                    xy[:, 1],
                    fmt,
                    color=color,
                    linewidth=1.8,
                    markersize=4.5,
                    label=f"step {step_rec.step} ({status})",
                )
        else:
            ax.text(
                0.5,
                0.5,
                "No model predictions\n(ended during warmup)",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=9,
                color="#64748b",
            )
        ax.invert_yaxis()  # Match HighwayEnv screen convention: +y (right) downward.
        ax.set(
            xlabel="Forward x (m, ego frame)",
            ylabel="Rightward y (m)",
            title=f"{label}: predicted waypoints (ego frame)",
        )
        ax.grid(alpha=0.25)
        ax.legend(loc="best", fontsize=8)

    # Row 2: Per-step SafetyLayer reason timeline.
    for col, (label, run) in enumerate(runs):
        ax = axes[1, col]
        steps_x = [s.step for s in run.steps]
        colors = [_SAFETY_COLORS.get(s.safety_reason, "#dc2626") for s in run.steps]
        ax.bar(steps_x, [1.0] * len(steps_x), width=0.82, color=colors, edgecolor="none")
        for s in run.steps:
            if s.safety_fallback:
                ax.text(
                    s.step,
                    0.5,
                    "F",
                    ha="center",
                    va="center",
                    color="#ffffff",
                    fontsize=7,
                    fontweight="bold",
                )
        seen_reasons = list(dict.fromkeys(s.safety_reason for s in run.steps))
        legend_handles = [
            patches.Patch(color=_SAFETY_COLORS.get(reason, "#dc2626"), label=reason)
            for reason in seen_reasons
        ]
        fb = run.metrics["fallback_count"]
        checks = run.metrics["safety_checks"]
        ax.set(
            xlim=(0.4, run.horizon + 0.6),
            ylim=(0.0, 1.35),
            yticks=[],
            xlabel="Simulation step (5 Hz)",
            title=f"{label}: per-step SafetyLayer reason ({fb}/{checks} fallbacks)",
        )
        ax.legend(handles=legend_handles, loc="upper right", fontsize=7.5, ncol=3, framealpha=0.9)

    # Row 3: Ego lateral position (world y / lane) and speed trajectory + outcome summary.
    for col, (label, run) in enumerate(runs):
        ax = axes[2, col]
        ts = [s.time_s for s in run.steps]
        ys = [s.post_ego.position_y for s in run.steps]
        vs = [s.post_ego.speed for s in run.steps]
        ax.plot(ts, ys, "-o", color="#2563eb", markersize=3.2, linewidth=1.8, label="Ego y (m)")
        for lane_idx in range(4):
            ax.axhline(lane_idx * 4.0, color="#cbd5e1", linestyle=":", linewidth=0.8, zorder=1)
        ax.set_ylim(13.5, -1.5)  # Lane 0 at top, Lane 3 at bottom.
        ax.set(
            xlabel="Simulation time (s)",
            ylabel="Road y (m, lane centers 0/4/8/12)",
        )
        ax.grid(alpha=0.2)

        ax_speed = ax.twinx()
        ax_speed.plot(ts, vs, "--", color="#0f766e", linewidth=1.6, alpha=0.85, label="Speed (m/s)")
        ax_speed.set_ylabel("Speed (m/s)", color="#0f766e")
        ax_speed.tick_params(axis="y", labelcolor="#0f766e")

        if run.issue_step is not None:
            ax.axvline(run.issue_step * run.dt, color="#475569", linestyle=":", linewidth=1.1)

        followed = run.metrics.get("followed")
        crashed = bool(run.metrics.get("crashed"))
        outcome_str = (
            f"followed={followed} | crashed={crashed} | lane_changes={run.metrics['lane_changes']}"
        )
        ax.set_title(f"{label}: trajectory & outcome ({outcome_str})", fontsize=9.0)

        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax_speed.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.5, framealpha=0.9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.print_figure(out_path, dpi=130)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(DEFAULT_CHECKPOINT_REL_PATH),
        help="Path to the EXP-24 best.pt checkpoint (absolute or relative to --backup-root)",
    )
    parser.add_argument(
        "--backup-root",
        type=Path,
        default=DEFAULT_DRIVE_BACKUP_ROOT,
        help=(
            "Mounted Google Drive backup root (default: /content/drive/MyDrive/hwil-phase10-backup)"
        ),
    )
    parser.add_argument(
        "--eval-config",
        type=Path,
        default=DEFAULT_EVAL_CONFIG,
        help="Phase 10 language evaluation YAML config",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SCENARIO_SEED,
        help="Scenario environment seed to replay twice (default: 100001)",
    )
    parser.add_argument(
        "--instruction",
        type=str,
        default=None,
        help="Optional instruction text override (default: select feasible held-out phrase)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for GIF, diagnostics PNG, and JSON summary",
    )
    parser.add_argument("--fps", type=float, default=5.0, help="Replay GIF playback FPS")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    torch.set_num_threads(1)

    ckpt_path = resolve_checkpoint_path(args.checkpoint, backup_root=args.backup_root)
    model, checkpoint = load_checkpoint(ckpt_path)
    meta = validate_phase10_checkpoint(checkpoint)
    normalizer = Normalizer.from_dict(checkpoint["normalization_stats"])

    print(f"Checkpoint: {ckpt_path}")
    print(f"Checkpoint SHA-256: {compute_file_sha256(ckpt_path)}")
    print(f"Checkpoint metadata: {json.dumps(meta, indent=2)}")
    if not meta["is_canonical_tokenizer"]:
        print(
            "WARNING: Checkpoint does not use canonical tokenizer "
            f"{WordTokenizer.CANONICAL_VERSION!r}. Make sure you pointed to the valid EXP-24 run."
        )
    print("\nRule-based parser & InstructionValidator demo:")
    print(show_parser_canonicalization(checkpoint))

    config = load_inherited_config(args.eval_config)
    config.update(load_eval_config(args.eval_config.parent / config["eval_config"]))

    correct_run, empty_run = run_paired_comparison(
        config,
        checkpoint,
        model,
        normalizer,
        env_seed=args.seed,
        instruction_text=args.instruction,
    )

    print("\nSide-by-side outcome summary:")
    print(format_outcome_summary(correct_run, empty_run))
    print("\nPer-step SafetyLayer & ego trace:")
    print(format_step_safety_table(correct_run, empty_run))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    gif_path = args.out_dir / "side_by_side_replay.gif"
    diag_path = args.out_dir / "side_by_side_diagnostics.png"
    summary_path = args.out_dir / "summary.json"

    n_frames = render_side_by_side_gif(correct_run, empty_run, gif_path, fps=args.fps)
    save_diagnostics_figure(correct_run, empty_run, diag_path)

    payload = {
        "checkpoint": str(ckpt_path),
        "checkpoint_metadata": meta,
        "env_seed": args.seed,
        "instruction_override": args.instruction,
        "gif_frames": n_frames,
        "correct": {
            "requested_text": correct_run.requested_text,
            "requested_instruction": correct_run.requested_instruction,
            "canonical_decoded": correct_run.canonical_decoded,
            "followed": correct_run.metrics.get("followed"),
            "crashed": bool(correct_run.metrics.get("crashed")),
            "fallback_count": int(correct_run.metrics["fallback_count"]),
            "safety_checks": int(correct_run.metrics["safety_checks"]),
            "fallback_reasons": fallback_reason_counts(correct_run),
        },
        "empty": {
            "requested_text": empty_run.requested_text,
            "requested_instruction": empty_run.requested_instruction,
            "canonical_decoded": empty_run.canonical_decoded,
            "followed": empty_run.metrics.get("followed"),
            "crashed": bool(empty_run.metrics.get("crashed")),
            "fallback_count": int(empty_run.metrics["fallback_count"]),
            "safety_checks": int(empty_run.metrics["safety_checks"]),
            "fallback_reasons": fallback_reason_counts(empty_run),
        },
    }
    summary_path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"\nSaved replay GIF ({n_frames} frames): {gif_path}")
    print(f"Saved diagnostics figure: {diag_path}")
    print(f"Saved summary JSON: {summary_path}")


if __name__ == "__main__":
    main()
