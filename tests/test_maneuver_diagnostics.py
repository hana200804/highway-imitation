"""Scoped tests for the opt-in pixel-safe step_observer hook and maneuver diagnostics."""

from __future__ import annotations

import csv
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from highway_env.envs.common.action import ContinuousAction

from hwil.config import load_config, load_inherited_config
from hwil.controller import ControlCommand, PurePursuitController
from hwil.dataset import Normalizer, compute_file_sha256
from hwil.eval import EgoSnapshot, Step, StepTelemetry, evaluate_episode, load_eval_config
from hwil.language import EgoState, Instruction, InstructionValidator, Scene, WordTokenizer
from hwil.language_eval import InstructionRollout
from hwil.maneuver_diagnostics import (
    EpisodeDiagnostic,
    TracingInstructionSource,
    analyze_waypoints,
    capture_t6_pixel_history,
    summarize_episodes_csv,
    trace_language_episode,
)
from hwil.models import build_model
from hwil.safety import SafetyConfig
from scripts import diagnose_exp24_maneuvers as diagnose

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


def test_trace_no_language_records_speed_without_instruction_tensors(monkeypatch):
    language = load_config(CONFIGS / "language.yaml")
    phrases = language["paraphrases"]
    tokenizer = WordTokenizer.fit(phrases["train"], **language["tokenizer"])
    monkeypatch.setattr(
        "hwil.language_eval.instruction_scene", lambda env: (EgoState(1, 20), Scene(3, 30))
    )
    rollout = InstructionRollout(
        lambda env: phrases["held_out"][Instruction.KEEP_LANE][0],
        InstructionValidator(tokenizer),
        phrases["held_out"],
        mode="no_language",
        seed=0,
        response_steps=2,
        speed_delta_mps=1.0,
    )
    tracer = TracingInstructionSource(rollout, tokenizer)
    batch = {"ego_speed": torch.tensor([[20.0]])}
    tracer.before_predict(None, 6, batch)

    record = tracer.inputs_by_step[6]
    assert set(batch) == {"ego_speed"}
    assert record.token_ids == ()
    assert record.decoded_tokens is None
    assert record.mask_sum == 0
    assert record.ego_speed_input == 20.0
    assert record.in_response_window
    assert tracer.metrics()["instruction_accepted"]


@pytest.mark.parametrize("ending", [None, "terminated", "truncated", "crashed"])
def test_capture_t6_uses_physical_idle_and_stops_on_episode_end(monkeypatch, ending):
    action_config = {"type": "ContinuousAction", "acceleration_range": (-2.0, 6.0)}
    config = {
        "traffic_envs": {"normal": {"id": "highway-v0", "config": {}}},
        "learned_action": action_config,
        "closed_loop": {"duration_s": 2.0},
        "sequence": {"history_frames": 5},
    }
    ego = SimpleNamespace(speed=20.0, lane_index=("0", "1", 2), crashed=False)
    env = SimpleNamespace(vehicle=ego)
    env.action_type = ContinuousAction(env, acceleration_range=action_config["acceleration_range"])
    actions = []

    def observation(step):
        return np.array([[[0, step + 1]]], dtype=np.uint8)

    def step(action):
        actions.append(action)
        control = env.action_type.get_action(action)
        ego.speed += control["acceleration"]
        ego.crashed = ending == "crashed"
        return observation(len(actions)), 0.0, ending == "terminated", ending == "truncated", {}

    wrapped = SimpleNamespace(unwrapped=env, reset=lambda seed: (observation(0), {}), step=step)
    monkeypatch.setattr(
        "hwil.maneuver_diagnostics.gym.make", lambda *args, **kwargs: nullcontext(wrapped)
    )

    if ending:
        with pytest.raises(ValueError, match="seed 42 ended at warmup step 1"):
            capture_t6_pixel_history(config, env_seed=42)
        assert len(actions) == 1
    else:
        pixels, speed, lane = capture_t6_pixel_history(config, env_seed=42)
        np.testing.assert_array_equal(pixels[:, 0, 1], [2, 3, 4, 5, 6])
        assert speed == 20.0
        assert lane == 2
        assert len(actions) == 5
    np.testing.assert_array_equal(actions, [[-0.5, 0.0]] * len(actions))


@pytest.mark.parametrize(
    "mismatch", [None, "split SHA-256", "observation shape", "observation stack"]
)
def test_diagnostic_cli_validates_checkpoints_and_records_provenance(
    tmp_path, monkeypatch, mismatch
):
    dataset = tmp_path / "dataset"
    split = dataset / "splits" / "split.json"
    split.parent.mkdir(parents=True)
    split.write_text("{}", encoding="utf-8")
    split_hash = compute_file_sha256(split)
    language_runs = tmp_path / "language"
    baseline_runs = tmp_path / "baseline"
    for directory in (language_runs, baseline_runs):
        path = directory / "seed0" / "best.pt"
        path.parent.mkdir(parents=True)
        path.write_bytes(directory.name.encode())
    output = tmp_path / "diagnostics"
    git = {"commit": "abc123", "dirty": False}
    monkeypatch.setattr(diagnose, "git_provenance", lambda repo: git)
    monkeypatch.setattr(diagnose.torch, "set_num_threads", lambda _: None)

    def load_checkpoint(path):
        language = path.is_relative_to(language_runs)
        return directory_models[language], {
            "split_file_sha256": "different" if mismatch == "split SHA-256" else split_hash,
            "normalization_stats": {
                "split_file_sha256": split_hash,
                "std_floor": 0.01,
                "ego": {"mean": [0.0] * 6, "std": [1.0] * 6},
                "nbr": {"mean": [0.0] * 6, "std": [1.0] * 6},
                "target": {"mean": [0.0] * 2, "std": [1.0] * 2},
            },
            "run_config": {
                "env": {
                    "config": {
                        "observation": {
                            "observation_shape": [64, 160]
                            if mismatch == "observation shape"
                            else [160, 64],
                            "stack_size": 4 if mismatch == "observation stack" else 5,
                        }
                    }
                }
            },
            "model_config": {"model": {"language": language}},
            "tokenizer": {} if language else None,
        }

    directory_models = {True: object(), False: object()}
    monkeypatch.setattr(diagnose, "load_checkpoint", load_checkpoint)
    monkeypatch.setattr(diagnose.pygame.display, "init", lambda: None)
    monkeypatch.setattr(diagnose.pygame.display, "get_driver", lambda: "test-display")
    monkeypatch.setattr(diagnose, "summarize_episodes_csv", lambda path: [])
    monkeypatch.setattr(diagnose, "summarize_train_split_geometry", lambda path: {})

    def trace(config, checkpoint, model, normalizer, *, training_seed, env_seed, mode):
        assert model is directory_models[False]
        assert checkpoint["tokenizer"] == {}
        return EpisodeDiagnostic(training_seed, env_seed, mode, {}, {}, [{"step": 1}])

    monkeypatch.setattr(diagnose, "trace_language_episode", trace)
    argv = [
        "--eval-config",
        str(CONFIGS / "eval_language_pixels_v2.yaml"),
        "--runs-dir",
        str(language_runs),
        "--no-language-runs-dir",
        str(baseline_runs),
        "--episodes-csv",
        str(tmp_path / "episodes.csv"),
        "--dataset-dir",
        str(dataset),
        "--trace-cases",
        "0:100002:no_language",
        "--probe-seeds",
        "--out-dir",
        str(output),
    ]
    if mismatch:
        with pytest.raises(ValueError, match=mismatch.replace("stack", "shape")):
            diagnose.main(argv)
        assert not output.exists()
        return

    diagnose.main(argv)
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["git"] == git
    assert summary["display_driver"] == "test-display"
    assert summary["split_sha256"] == split_hash
    assert summary["config"]["controller"]
    assert summary["checkpoint_sha256"] == {
        "language": {"0": compute_file_sha256(language_runs / "seed0" / "best.pt")},
        "no_language": {"0": compute_file_sha256(baseline_runs / "seed0" / "best.pt")},
    }
    assert summary["wall_clock_seconds"] >= 0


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
