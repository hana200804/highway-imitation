"""Scoped tests for the opt-in pixel-safe step_observer hook and maneuver diagnostics."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
import torch

from hwil.config import load_inherited_config
from hwil.controller import ControlCommand, PurePursuitController
from hwil.dataset import Normalizer
from hwil.eval import EgoSnapshot, Step, StepTelemetry, evaluate_episode, load_eval_config
from hwil.language import Instruction, WordTokenizer
from hwil.maneuver_diagnostics import (
    analyze_waypoints,
    summarize_episodes_csv,
    trace_language_episode,
)
from hwil.models import build_model
from hwil.safety import SafetyConfig

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
TIMING_KEYS = {"mean_inference_ms", "mean_obs_age_ms"}


def _deterministic_metrics(metrics: dict) -> dict:
    return {key: value for key, value in metrics.items() if key not in TIMING_KEYS}


def _tiny_pixel_language_fixture():
    eval_cfg = load_inherited_config(CONFIGS / "eval_language_pixels_v2.yaml")
    eval_cfg.update(load_eval_config(CONFIGS / "eval_closed_loop_pixels_speed_v2.yaml"))
    eval_cfg["closed_loop"] = {
        **eval_cfg["closed_loop"],
        "duration_s": 1.6,
        "response_steps": 2,
    }
    eval_cfg["traffic_envs"]["normal"]["config"] = {
        **eval_cfg["traffic_envs"]["normal"]["config"],
        "duration": 1.6,
        "vehicles_count": 3,
    }
    lang_cfg = load_inherited_config(CONFIGS / "language_pixels_v2.yaml")
    train_phrases = lang_cfg["paraphrases"]["train"]
    tokenizer = WordTokenizer.fit(
        train_phrases, max_length=lang_cfg["tokenizer"]["max_length"]
    ).with_canonical_commands(train_phrases)

    model_cfg = {
        "model": {
            "type": "pixels_speed",
            "d_model": 16,
            "language": True,
            "instruction_vocab_size": tokenizer.vocab_size,
            "instruction_max_length": tokenizer.max_length,
        },
        "sequence": eval_cfg["sequence"],
    }
    torch.manual_seed(0)
    model = build_model(model_cfg).eval()
    normalizer = Normalizer.from_dict(
        {
            "data_version": "v2-pixels",
            "split_file_sha256": "test-hash",
            "std_floor": 0.01,
            "ego": {"mean": [0.0] * 6, "std": [1.0] * 6},
            "nbr": {"mean": [0.0] * 6, "std": [1.0] * 6},
            "target": {"mean": [24.0, 0.0], "std": [12.0, 0.6]},
        }
    )
    checkpoint = {
        "tokenizer": tokenizer.to_dict(),
        "normalization_stats": normalizer.to_dict(),
        "run_config": {
            "language": {
                "annotations": {
                    "paraphrases": lang_cfg["paraphrases"],
                    "validator": lang_cfg["validator"],
                }
            }
        },
    }
    return eval_cfg, checkpoint, model, normalizer


def test_analyze_waypoints_separates_intent_controller_and_safety():
    controller = PurePursuitController()
    safety_cfg = SafetyConfig()

    # Delayed lane-right trajectory: strong +3.6m horizon intent, but tiny negative y[0..2].
    xs = np.arange(1, 11, dtype=np.float64) * 5.0
    ys = np.array([-0.01, -0.03, -0.05, 0.37, 1.22, 2.02, 2.61, 3.09, 3.37, 3.57])
    lane_right = analyze_waypoints(np.column_stack([xs, ys]), 25.0, controller, safety_cfg)
    assert lane_right["wp_y10_m"] == pytest.approx(3.57)
    assert lane_right["lookahead_seg"] == 2
    assert lane_right["lookahead_y_m"] < 0.0
    assert lane_right["raw_steering_rad"] < 0.0

    # Collapsed initial speed with upward internal ramp: trips a0 < -10 m/s^2 and speed_error < 0.
    chord_vs = np.array([21.67, 24.70, 25.44, 24.60, 25.58, 25.53, 25.75, 26.47, 25.47, 24.02])
    xs_speed = np.cumsum(chord_vs * safety_cfg.dt)
    speed_up = analyze_waypoints(
        np.column_stack([xs_speed, np.zeros(10)]), 25.0, controller, safety_cfg
    )
    assert speed_up["dv_internal_mps"] > 2.0
    assert speed_up["a0_mps2"] < -safety_cfg.max_accel_mps2
    assert speed_up["worst_accel_idx"] == 0
    assert speed_up["speed_error_mps"] < 0.0


def test_step_observer_matches_unhooked_pixel_eval():
    eval_cfg, _, model, normalizer = _tiny_pixel_language_fixture()
    env = eval_cfg["traffic_envs"]["normal"]
    run_cfg = {
        **eval_cfg,
        "env": {
            "id": env["id"],
            "config": {**env["config"], "action": eval_cfg["learned_action"]},
        },
    }
    # Use a non-language pixel_speed model to test evaluate_episode on GrayscaleObservation.
    plain_model = build_model(
        {
            "model": {"type": "pixels_speed", "d_model": 16, "language": False},
            "sequence": eval_cfg["sequence"],
        }
    ).eval()

    baseline = evaluate_episode(run_cfg, seed=100000, policy=(plain_model, normalizer))
    seen: list[StepTelemetry] = []

    def observer(item: StepTelemetry) -> None:
        seen.append(item)
        if item.waypoints is not None:
            item.waypoints[:] = -999.0

    hooked = evaluate_episode(
        run_cfg,
        seed=100000,
        policy=(plain_model, normalizer),
        step_observer=observer,
    )
    assert len(seen) == baseline["steps_survived"]
    assert all(item.safety_reason == "WARMUP" and item.waypoints is None for item in seen[:5])
    assert all(item.waypoints is not None and item.waypoints.shape == (10, 2) for item in seen[5:])
    assert _deterministic_metrics(hooked) == _deterministic_metrics(baseline)


def test_trace_language_episode_tracks_validator_inputs_and_window_fallback():
    eval_cfg, checkpoint, model, normalizer = _tiny_pixel_language_fixture()
    diag = trace_language_episode(
        eval_cfg,
        checkpoint,
        model,
        normalizer,
        training_seed=0,
        env_seed=100002,
        mode="correct",
    )
    assert diag.validator_summary["accepted"] is True
    assert diag.validator_summary["reason"] == "OK"
    assert diag.validator_summary["issue_step"] == 6
    assert diag.validator_summary["parsed_instruction"] in {inst.value for inst in Instruction}

    # Steps 1..5 are warmup; steps 6..7 are in response_steps=2; step 8 falls back to KEEP_LANE.
    by_step = {row["step"]: row for row in diag.steps}
    assert by_step[5]["predictor_input_decoded"] is None
    assert by_step[6]["in_response_window"] is True
    assert by_step[6]["predictor_input_decoded"] is not None
    assert by_step[6]["predictor_ego_speed"] == pytest.approx(by_step[6]["pre_speed_mps"])
    if 8 in by_step:
        assert by_step[8]["in_response_window"] is False
        assert by_step[8]["predictor_input_decoded"] == "keep your lane"


def test_summarize_episodes_csv(tmp_path: Path):
    csv_path = tmp_path / "episodes.csv"
    fieldnames = [
        "training_seed",
        "mode",
        "requested_instruction",
        "instruction_accepted",
        "instruction_step",
        "followed",
        "crashed",
        "off_road_steps",
        "lane_changes",
        "safety_checks",
        "rejections",
        "reject_INFEASIBLE_ACCEL",
        "first_rejection_step",
        "final_speed_mps",
    ]
    rows = [
        {
            "training_seed": "0",
            "mode": "correct",
            "requested_instruction": "SPEED_UP",
            "instruction_accepted": "True",
            "instruction_step": "6",
            "followed": "False",
            "crashed": "False",
            "off_road_steps": "0",
            "lane_changes": "0",
            "safety_checks": "25",
            "rejections": "4",
            "reject_INFEASIBLE_ACCEL": "4",
            "first_rejection_step": "6",
            "final_speed_mps": "23.0",
        },
        {
            "training_seed": "0",
            "mode": "correct",
            "requested_instruction": "SPEED_UP",
            "instruction_accepted": "True",
            "instruction_step": "6",
            "followed": "False",
            "crashed": "True",
            "off_road_steps": "0",
            "lane_changes": "0",
            "safety_checks": "10",
            "rejections": "5",
            "reject_INFEASIBLE_ACCEL": "5",
            "first_rejection_step": "6",
            "final_speed_mps": "21.0",
        },
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = summarize_episodes_csv(csv_path)
    assert len(summary) == 1
    item = summary[0]
    assert item["episodes"] == 2
    assert item["accepted"] == 2
    assert item["validator_rejected"] == 0
    assert item["followed"] == 0
    assert item["crashed"] == 1
    assert item["safety_rejections"] == 9
    assert item["safety_checks"] == 35
    assert item["first_rej_at_issue_step"] == 2
    assert item["mean_final_speed_mps"] == pytest.approx(22.0)


def test_trace_language_episode_forwards_override_hook_and_observer(monkeypatch):
    import hwil.maneuver_diagnostics as md

    eval_cfg, checkpoint, model, normalizer = _tiny_pixel_language_fixture()
    captured: dict[str, object] = {}
    observed: list[StepTelemetry] = []
    sentinel_hook = object()

    def fake_evaluate_episode(cfg, seed, policy, *, instruction_source, hook, step_observer):
        captured["seed"] = seed
        captured["hook"] = hook
        captured["instruction_source"] = instruction_source
        captured["override_text"] = instruction_source.inner.source(None)
        ego = EgoSnapshot(
            speed=24.0,
            lane=1,
            lane_offset_m=0.0,
            heading_rad=0.0,
            position_x=50.0,
            position_y=4.0,
            on_road=True,
            crashed=False,
        )
        telemetry = StepTelemetry(
            step=1,
            pre_ego=ego,
            post_ego=ego,
            waypoints=None,
            safety_reason="WARMUP",
            command=ControlCommand(0.0, 0.0),
            recorded=Step(24.0, 0.0, 0.0, 4.8, False, False),
            terminated=False,
            truncated=True,
        )
        step_observer(telemetry)
        return {"steps_survived": 1, "crashed": False}

    monkeypatch.setattr(md, "evaluate_episode", fake_evaluate_episode)
    diag = trace_language_episode(
        eval_cfg,
        checkpoint,
        model,
        normalizer,
        training_seed=0,
        env_seed=100001,
        mode="correct",
        instruction_text="Switch to the left lane",
        hook=sentinel_hook,  # type: ignore[arg-type]
        step_observer=observed.append,
    )
    assert captured["seed"] == 100001
    assert captured["hook"] is sentinel_hook
    assert captured["override_text"] == "Switch to the left lane"
    assert len(observed) == 1
    assert len(diag.steps) == 1
    assert diag.episode_metrics["steps_survived"] == 1
