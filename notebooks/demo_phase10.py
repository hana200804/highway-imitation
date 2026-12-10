"""Run a paired Phase 10 pixel+language closed-loop demo (correct vs. empty instruction)."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import torch
from matplotlib import patches
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from hwil.config import Config, git_provenance, load_inherited_config
from hwil.dataset import Normalizer, compute_file_sha256
from hwil.eval import EgoSnapshot, StepTelemetry, load_eval_config
from hwil.language import (
    EgoState,
    Instruction,
    InstructionValidator,
    Scene,
    ValidatorConfig,
    WordTokenizer,
)
from hwil.maneuver_diagnostics import trace_language_episode
from hwil.replay_plot import (
    FrameSnapshot,
    SceneFrame,
    SceneRecorder,
    VehicleBox,
    render_snapshot_rgb,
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
_REMOTE_SCHEMES = {"http", "https", "ftp", "ftps", "s3", "gs"}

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


def _reject_remote_url(value: str | Path, *, field: str) -> str:
    raw = str(value).strip()
    normalized = raw.replace("\\", "/")
    parsed = urlparse(normalized)
    if parsed.scheme.lower() in _REMOTE_SCHEMES or "://" in normalized:
        raise ValueError(
            f"Remote URL downloads are disabled ({field}); "
            "provide a local or mounted Google Drive path."
        )
    return raw


def resolve_checkpoint_path(
    checkpoint_path: str | Path,
    *,
    backup_root: str | Path = DEFAULT_DRIVE_BACKUP_ROOT,
) -> Path:
    """Resolve a local or mounted Google Drive checkpoint path and reject remote URLs."""
    raw_ckpt = _reject_remote_url(checkpoint_path, field="checkpoint")
    raw_root = _reject_remote_url(backup_root, field="backup_root")
    if not raw_ckpt:
        raise ValueError("Checkpoint path must not be empty.")
    candidate = Path(raw_ckpt)
    if candidate.is_absolute():
        resolved = candidate
    else:
        if not raw_root:
            raise ValueError("Backup root must not be empty for a relative checkpoint path.")
        resolved = Path(raw_root) / candidate
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Checkpoint file not found: {resolved}. "
            "Mount Google Drive and verify your EXP-24 path under MyDrive/hwil-phase10-backup."
        )
    return resolved.resolve()


def _normalize_observation_config(obs: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(obs, Mapping):
        return None
    normalized = dict(obs)
    if "observation_shape" in normalized:
        normalized["observation_shape"] = list(normalized["observation_shape"])
    return normalized


def validate_phase10_checkpoint(
    checkpoint: Mapping[str, Any],
    *,
    eval_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify a Phase 10 pixel+speed+language checkpoint and match it against eval_config."""
    model_config = checkpoint.get("model_config", {})
    model_cfg = model_config.get("model", {})
    if model_cfg.get("type") != "pixels_speed" or not model_cfg.get("language"):
        raise ValueError(
            "Expected a Phase 10 pixels_speed language checkpoint "
            f"(got type={model_cfg.get('type')!r}, language={model_cfg.get('language')!r})."
        )
    for required_key in ("tokenizer", "normalization_stats", "run_config"):
        if required_key not in checkpoint:
            raise ValueError(f"Checkpoint is missing required field: {required_key!r}")

    run_cfg = checkpoint["run_config"]
    if eval_config is not None:
        if model_config.get("sequence") != eval_config["sequence"]:
            raise ValueError(
                "Checkpoint sequence config does not match evaluation settings: "
                f"checkpoint={model_config.get('sequence')!r}, "
                f"expected={eval_config['sequence']!r}"
            )
        expected_obs = _normalize_observation_config(
            eval_config["traffic_envs"]["normal"]["config"]["observation"]
        )
        ckpt_obs = _normalize_observation_config(
            run_cfg.get("env", {}).get("config", {}).get("observation")
        )
        if ckpt_obs != expected_obs:
            raise ValueError(
                "Checkpoint observation does not match pixel evaluation settings: "
                f"checkpoint={ckpt_obs!r}, expected={expected_obs!r}"
            )

    tokenizer_version = checkpoint["tokenizer"].get("version")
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
    """Run one closed-loop episode via hwil.maneuver_diagnostics.trace_language_episode."""
    if mode not in {"correct", "empty"}:
        raise ValueError(f"Expected mode 'correct' or 'empty', got {mode!r}")

    dt = float(config["sequence"]["dt"])
    horizon = ceil(
        config["closed_loop"]["duration_s"]
        * config["traffic_envs"]["normal"]["config"]["policy_frequency"]
    )
    recorder = SceneRecorder()
    telemetries: list[StepTelemetry] = []

    def capture_step(telemetry: StepTelemetry) -> None:
        recorder.finalize_step()
        telemetries.append(telemetry)

    diag = trace_language_episode(
        config,
        checkpoint,
        model,
        normalizer,
        training_seed=int(checkpoint.get("run_config", {}).get("seed", 0)),
        env_seed=env_seed,
        mode=mode,
        instruction_text=instruction_text,
        hook=recorder,
        step_observer=capture_step,
    )

    steps: list[StepRecord] = []
    for idx, (telemetry, row) in enumerate(zip(telemetries, diag.steps, strict=True)):
        reason = telemetry.safety_reason or "UNKNOWN"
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
                decoded_input=row["predictor_input_decoded"],
                in_response_window=bool(row["in_response_window"]),
                scene=recorder.frames[idx] if idx < len(recorder.frames) else None,
            )
        )

    vs = diag.validator_summary
    issue_step = vs["issue_step"]
    by_step = {row["step"]: row for row in diag.steps}
    canonical_decoded = (
        by_step[issue_step]["predictor_input_decoded"]
        if issue_step is not None and issue_step in by_step
        else None
    )
    return EpisodeRun(
        mode=mode,
        env_seed=env_seed,
        horizon=horizon,
        dt=dt,
        requested_text=vs["requested_text"],
        requested_instruction=vs["parsed_instruction"],
        input_text=vs["input_text"],
        input_instruction=vs["input_instruction"],
        canonical_decoded=canonical_decoded,
        validator_accepted=bool(vs["accepted"]),
        validator_reason=vs["reason"],
        issue_step=issue_step,
        metrics=diag.episode_metrics,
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
    kwargs = dict(env_seed=env_seed, instruction_text=instruction_text)
    return (
        run_single_episode(config, checkpoint, model, normalizer, mode="correct", **kwargs),
        run_single_episode(config, checkpoint, model, normalizer, mode="empty", **kwargs),
    )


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
        return [first, in_window[len(in_window) // 2]]
    return [first, predicted[-1]] if len(predicted) > 1 else [first]


def format_outcome_summary(correct_run: EpisodeRun, empty_run: EpisodeRun) -> str:
    """Format a side-by-side outcome summary table for the paired scenario."""

    def _bool_label(value: Any) -> str:
        return "N/A" if value is None else ("YES" if bool(value) else "NO")

    def _reasons_str(run: EpisodeRun) -> str:
        counts = fallback_reason_counts(run)
        return ", ".join(f"{k}={v}" for k, v in counts.items()) if counts else "none"

    specs: list[tuple[str, Any]] = [
        ("Scenario seed", lambda r: str(r.env_seed)),
        ("Requested phrase", lambda r: repr(r.requested_text)),
        ("Requested class", lambda r: str(r.requested_instruction)),
        ("Validator decision", lambda r: f"{r.validator_accepted} ({r.validator_reason})"),
        ("Model input (canonical)", lambda r: repr(r.canonical_decoded)),
        ("Maneuver completed", lambda r: _bool_label(r.metrics.get("followed"))),
        ("Collision (crashed)", lambda r: _bool_label(r.metrics.get("crashed"))),
        ("Steps survived", lambda r: f"{r.metrics['steps_survived']}/{r.horizon}"),
        ("Lane changes", lambda r: str(r.metrics["lane_changes"])),
        ("Off-road steps", lambda r: str(r.metrics["off_road_steps"])),
        ("Distance (m)", lambda r: f"{r.metrics['distance_m']:.2f}"),
        ("Final speed (m/s)", lambda r: f"{r.metrics['final_speed_mps']:.2f}"),
        ("Final lane", lambda r: str(r.metrics["final_lane"])),
        (
            "Safety fallbacks / checks",
            lambda r: f"{r.metrics['fallback_count']}/{r.metrics['safety_checks']}",
        ),
        ("Fallback reasons", _reasons_str),
    ]
    rows = [(name, fn(correct_run), fn(empty_run)) for name, fn in specs]
    col1 = max(len("Metric"), *(len(r[0]) for r in rows))
    col2 = max(len("Correct instruction"), *(len(r[1]) for r in rows))
    col3 = max(len("Empty instruction"), *(len(r[2]) for r in rows))
    header = f"{'Metric':<{col1}} | {'Correct instruction':<{col2}} | {'Empty instruction':<{col3}}"
    divider = f"{'-' * col1}-+-{'-' * col2}-+-{'-' * col3}"
    return "\n".join(
        [header, divider, *(f"{a:<{col1}} | {b:<{col2}} | {c:<{col3}}" for a, b, c in rows)]
    )


def format_step_safety_table(correct_run: EpisodeRun, empty_run: EpisodeRun) -> str:
    """Format a compact per-step table of SafetyLayer reasons, speed, lane, and horizon y."""
    max_len = max(len(correct_run.steps), len(empty_run.steps))
    lines = [
        "Step |  t(s) | Correct: Safety / v(m/s) / L / wp_y10 "
        "| Empty: Safety / v(m/s) / L / wp_y10",
        "-----+-------+-----------------------------------------"
        "+--------------------------------------",
    ]

    def _fmt(step: StepRecord | None) -> str:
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
        lines.append(f"{ref.step:4d} | {ref.time_s:5.1f} | {_fmt(c_step):<39} | {_fmt(e_step)}")
    return "\n".join(lines)


def show_parser_canonicalization(checkpoint: Mapping[str, Any]) -> str:
    """Demonstrate how the rule-based parser maps paraphrases and rejects unsupported text."""
    tokenizer = WordTokenizer.from_dict(checkpoint["tokenizer"])
    annotation = checkpoint["run_config"]["language"]["annotations"]
    validator = InstructionValidator(tokenizer, ValidatorConfig(**annotation["validator"]))
    ego = EgoState(lane_index=1, speed_mps=22.0)
    scene = Scene(lane_count=4, speed_limit_mps=30.0)

    samples = [
        *(
            phrase
            for label in (Instruction.LANE_LEFT, Instruction.SLOW_DOWN)
            for phrase in annotation["paraphrases"]["held_out"][label.value][:2]
        ),
        "",
        "Teleport now",
    ]
    lines = [f"Tokenizer version: {checkpoint['tokenizer']['version']}"]
    for text in samples:
        decision = validator.assess(text, ego, scene)
        ids, _ = tokenizer.encode(text)
        lines.append(
            f"  {text!r:30} -> accepted={decision.accepted!s:5} "
            f"reason={decision.reason.value:<12} canonical={tokenizer.decode(ids)!r}"
        )
    return "\n".join(lines)


def _fallback_vehicle_box(ego: EgoSnapshot) -> VehicleBox:
    return VehicleBox(
        x=ego.position_x,
        y=ego.position_y,
        heading=ego.heading_rad,
        speed=ego.speed,
        length=5.0,
        width=2.0,
        crashed=ego.crashed,
    )


def _step_to_snapshot(
    run: EpisodeRun,
    step_rec: StepRecord,
    *,
    title_prefix: str,
    ended_earlier: bool,
) -> FrameSnapshot:
    scene = step_rec.scene
    ego_box = scene.ego if scene is not None else _fallback_vehicle_box(step_rec.pre_ego)
    post_ego_box = scene.post_ego if scene is not None else _fallback_vehicle_box(step_rec.post_ego)
    lane_centers = scene.lane_centers_y if scene is not None else (0.0, 4.0, 8.0, 12.0)
    lane_width = scene.lane_width_m if scene is not None else 4.0
    neighbors = scene.neighbors if scene is not None else ()
    pred_world = (
        ego_to_world(step_rec.waypoints, np.array([ego_box.x, ego_box.y]), ego_box.heading)
        if step_rec.waypoints is not None
        else None
    )

    extra_notes: list[str] = []
    if ended_earlier:
        extra_notes.append(f"ENDED @ step {step_rec.step}")
    if step_rec.step == run.steps[-1].step:
        followed = run.metrics.get("followed")
        if followed is True:
            extra_notes.append("FOLLOWED")
        elif followed is False:
            extra_notes.append("NOT FOLLOWED")

    input_desc = step_rec.decoded_input if step_rec.decoded_input is not None else "(warmup)"
    return FrameSnapshot(
        step=step_rec.step,
        horizon=run.horizon,
        time_s=step_rec.time_s,
        policy_label=f"{title_prefix} | {input_desc!r}",
        density="normal",
        env_seed=run.env_seed,
        lane_centers_y=lane_centers,
        lane_width_m=lane_width,
        ego=ego_box,
        post_ego=post_ego_box,
        post_off_road=step_rec.off_road,
        neighbors=neighbors,
        pred_waypoints_world=pred_world,
        expert_waypoints_world=None,
        safety_accepted=(None if step_rec.waypoints is None else not step_rec.safety_fallback),
        safety_reason=step_rec.safety_reason,
        cmd_accel=step_rec.command_accel,
        cmd_steer=step_rec.command_steer,
        extra_notes=tuple(extra_notes),
    )


def render_side_by_side_frame(
    correct_run: EpisodeRun, empty_run: EpisodeRun, frame_index: int
) -> np.ndarray:
    """Render one synchronized side-by-side RGB uint8 frame via hwil.replay_plot."""
    if not correct_run.steps or not empty_run.steps:
        raise ValueError("Both runs must contain at least one step to render replay frames.")
    c_step = correct_run.steps[min(frame_index, len(correct_run.steps) - 1)]
    e_step = empty_run.steps[min(frame_index, len(empty_run.steps) - 1)]
    left = render_snapshot_rgb(
        _step_to_snapshot(
            correct_run,
            c_step,
            title_prefix="Correct",
            ended_earlier=frame_index >= len(correct_run.steps),
        )
    )
    right = render_snapshot_rgb(
        _step_to_snapshot(
            empty_run,
            e_step,
            title_prefix="Empty",
            ended_earlier=frame_index >= len(empty_run.steps),
        )
    )
    divider = np.full((left.shape[0], 4, 3), 203, dtype=np.uint8)
    return np.concatenate([left, divider, right], axis=1)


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

    for col, (label, run) in enumerate(
        (("Correct instruction", correct_run), ("Empty instruction", empty_run))
    ):
        # Row 1: Ego-frame predicted waypoints.
        ax_wp = axes[0, col]
        ax_wp.scatter(0.0, 0.0, marker="+", s=70, color="black", zorder=5, label="Ego at t")
        chosen = select_waypoint_steps(run)
        if chosen:
            for (color, fmt), step_rec in zip((("#2563eb", "-o"), ("#ea580c", "--x")), chosen):
                assert step_rec.waypoints is not None
                status = (
                    f"FALLBACK:{step_rec.safety_reason}"
                    if step_rec.safety_fallback
                    else step_rec.safety_reason
                )
                ax_wp.plot(
                    step_rec.waypoints[:, 0],
                    step_rec.waypoints[:, 1],
                    fmt,
                    color=color,
                    linewidth=1.8,
                    markersize=4.5,
                    label=f"step {step_rec.step} ({status})",
                )
        else:
            ax_wp.text(
                0.5,
                0.5,
                "No model predictions\n(ended during warmup)",
                transform=ax_wp.transAxes,
                ha="center",
                va="center",
                fontsize=9,
                color="#64748b",
            )
        ax_wp.invert_yaxis()
        ax_wp.set(
            xlabel="Forward x (m, ego frame)",
            ylabel="Rightward y (m)",
            title=f"{label}: predicted waypoints (ego frame)",
        )
        ax_wp.grid(alpha=0.25)
        ax_wp.legend(loc="best", fontsize=8)

        # Row 2: Per-step SafetyLayer reason timeline.
        ax_safe = axes[1, col]
        steps_x = [s.step for s in run.steps]
        colors = [_SAFETY_COLORS.get(s.safety_reason, "#dc2626") for s in run.steps]
        ax_safe.bar(steps_x, [1.0] * len(steps_x), width=0.82, color=colors, edgecolor="none")
        for s in run.steps:
            if s.safety_fallback:
                ax_safe.text(
                    s.step,
                    0.5,
                    "F",
                    ha="center",
                    va="center",
                    color="#ffffff",
                    fontsize=7,
                    fontweight="bold",
                )
        legend_handles = [
            patches.Patch(color=_SAFETY_COLORS.get(reason, "#dc2626"), label=reason)
            for reason in dict.fromkeys(s.safety_reason for s in run.steps)
        ]
        ax_safe.set(
            xlim=(0.4, run.horizon + 0.6),
            ylim=(0.0, 1.35),
            yticks=[],
            xlabel="Simulation step (5 Hz)",
            title=(
                f"{label}: per-step SafetyLayer reason "
                f"({run.metrics['fallback_count']}/{run.metrics['safety_checks']} fallbacks)"
            ),
        )
        ax_safe.legend(
            handles=legend_handles, loc="upper right", fontsize=7.5, ncol=3, framealpha=0.9
        )

        # Row 3: Ego lateral position (world y / lane) and speed trajectory.
        ax_traj = axes[2, col]
        ts = [s.time_s for s in run.steps]
        ax_traj.plot(
            ts,
            [s.post_ego.position_y for s in run.steps],
            "-o",
            color="#2563eb",
            markersize=3.2,
            linewidth=1.8,
            label="Ego y (m)",
        )
        for lane_idx in range(4):
            ax_traj.axhline(lane_idx * 4.0, color="#cbd5e1", linestyle=":", linewidth=0.8, zorder=1)
        ax_traj.set_ylim(13.5, -1.5)
        ax_traj.set(xlabel="Simulation time (s)", ylabel="Road y (m, lane centers 0/4/8/12)")
        ax_traj.grid(alpha=0.2)

        ax_speed = ax_traj.twinx()
        ax_speed.plot(
            ts,
            [s.post_ego.speed for s in run.steps],
            "--",
            color="#0f766e",
            linewidth=1.6,
            alpha=0.85,
            label="Speed (m/s)",
        )
        ax_speed.set_ylabel("Speed (m/s)", color="#0f766e")
        ax_speed.tick_params(axis="y", labelcolor="#0f766e")
        if run.issue_step is not None:
            ax_traj.axvline(run.issue_step * run.dt, color="#475569", linestyle=":", linewidth=1.1)

        outcome_str = (
            f"followed={run.metrics.get('followed')} | "
            f"crashed={bool(run.metrics.get('crashed'))} | "
            f"lane_changes={run.metrics['lane_changes']}"
        )
        ax_traj.set_title(f"{label}: trajectory & outcome ({outcome_str})", fontsize=9.0)
        h1, l1 = ax_traj.get_legend_handles_labels()
        h2, l2 = ax_speed.get_legend_handles_labels()
        ax_traj.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.5, framealpha=0.9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.print_figure(out_path, dpi=130)


def _resolve_repo_git(repo_dir: Path = _REPO) -> dict[str, Any]:
    try:
        return git_provenance(repo_dir)
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def _run_summary_dict(run: EpisodeRun) -> dict[str, Any]:
    return {
        "requested_text": run.requested_text,
        "requested_instruction": run.requested_instruction,
        "canonical_decoded": run.canonical_decoded,
        "followed": run.metrics.get("followed"),
        "crashed": bool(run.metrics.get("crashed")),
        "fallback_count": int(run.metrics["fallback_count"]),
        "safety_checks": int(run.metrics["safety_checks"]),
        "fallback_reasons": fallback_reason_counts(run),
    }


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
        type=str,
        default=str(DEFAULT_DRIVE_BACKUP_ROOT),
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

    config = load_inherited_config(args.eval_config)
    config.update(load_eval_config(args.eval_config.parent / config["eval_config"]))

    ckpt_path = resolve_checkpoint_path(args.checkpoint, backup_root=args.backup_root)
    model, checkpoint = load_checkpoint(ckpt_path)
    meta = validate_phase10_checkpoint(checkpoint, eval_config=config)
    normalizer = Normalizer.from_dict(checkpoint["normalization_stats"])
    repo_git = _resolve_repo_git(_REPO)

    size_mib = ckpt_path.stat().st_size / (1024 * 1024)
    print(f"Repo commit: {repo_git['commit']} (dirty={repo_git['dirty']})")
    print(f"Checkpoint: {ckpt_path} ({size_mib:.2f} MiB)")
    print(f"Checkpoint SHA-256: {compute_file_sha256(ckpt_path)}")
    print(f"Checkpoint metadata: {json.dumps(meta, indent=2)}")
    if not meta["is_canonical_tokenizer"]:
        print(
            "WARNING: Checkpoint does not use canonical tokenizer "
            f"{WordTokenizer.CANONICAL_VERSION!r}. Make sure you pointed to the valid EXP-24 run."
        )
    print("\nRule-based parser & InstructionValidator demo:")
    print(show_parser_canonicalization(checkpoint))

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
        "repo_commit": repo_git["commit"],
        "repo_dirty": repo_git["dirty"],
        "checkpoint": str(ckpt_path),
        "checkpoint_metadata": meta,
        "env_seed": args.seed,
        "instruction_override": args.instruction,
        "gif_frames": n_frames,
        "correct": _run_summary_dict(correct_run),
        "empty": _run_summary_dict(empty_run),
    }
    summary_path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"\nSaved replay GIF ({n_frames} frames): {gif_path}")
    print(f"Saved diagnostics figure: {diag_path}")
    print(f"Saved summary JSON: {summary_path}")


if __name__ == "__main__":
    main()
