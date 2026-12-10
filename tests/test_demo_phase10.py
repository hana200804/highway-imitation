"""Fast unit tests for Phase 10 Colab demo helpers (no simulator rollouts)."""

from __future__ import annotations

import ast
import json
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from hwil.eval import EgoSnapshot
from hwil.language import WordTokenizer
from hwil.replay_plot import VehicleBox
from notebooks.demo_phase10 import (
    EpisodeRun,
    SceneFrame,
    StepRecord,
    fallback_reason_counts,
    format_outcome_summary,
    format_step_safety_table,
    render_side_by_side_gif,
    resolve_checkpoint_path,
    save_diagnostics_figure,
    select_waypoint_steps,
    show_parser_canonicalization,
    validate_phase10_checkpoint,
)


def _synthetic_run(*, mode: str, followed: bool, crashed: bool, steps_count: int = 8) -> EpisodeRun:
    steps: list[StepRecord] = []
    for step in range(1, steps_count + 1):
        is_warmup = step <= 5
        is_fallback = step == 6 and mode == "correct"
        reason = "WARMUP" if is_warmup else ("INFEASIBLE_ACCEL" if is_fallback else "OK")
        lane = 1 if (mode == "correct" and step >= 7) else 2
        y = lane * 4.0
        x = 50.0 + step * 4.5
        pre = EgoSnapshot(
            speed=24.0,
            lane=2 if step < 7 or mode == "empty" else 1,
            lane_offset_m=0.0,
            heading_rad=0.0,
            position_x=x,
            position_y=8.0 if step < 7 or mode == "empty" else 4.0,
            on_road=True,
            crashed=False,
        )
        post_crashed = crashed and step == steps_count
        post = EgoSnapshot(
            speed=23.5 if not is_fallback else 23.1,
            lane=lane,
            lane_offset_m=0.0,
            heading_rad=0.0,
            position_x=x + 4.5,
            position_y=y,
            on_road=True,
            crashed=post_crashed,
        )
        waypoints = None
        if not is_warmup:
            xs = np.arange(1, 11, dtype=np.float32) * 4.5
            ys = np.linspace(0.0, -3.5 if mode == "correct" else 0.0, 10, dtype=np.float32)
            waypoints = np.column_stack([xs, ys])
        scene = SceneFrame(
            lane_centers_y=(0.0, 4.0, 8.0, 12.0),
            lane_width_m=4.0,
            ego=VehicleBox(
                x=pre.position_x,
                y=pre.position_y,
                heading=0.0,
                speed=pre.speed,
                length=5.0,
                width=2.0,
                crashed=False,
            ),
            neighbors=(
                VehicleBox(
                    x=pre.position_x + 20.0,
                    y=8.0,
                    heading=0.0,
                    speed=21.0,
                    length=5.0,
                    width=2.0,
                    crashed=False,
                ),
            ),
        )
        steps.append(
            StepRecord(
                step=step,
                time_s=step * 0.2,
                pre_ego=pre,
                post_ego=post,
                waypoints=waypoints,
                safety_reason=reason,
                safety_fallback=is_fallback,
                command_accel=-2.0 if is_fallback else -0.1,
                command_steer=0.0 if is_fallback else (-0.04 if mode == "correct" else 0.0),
                off_road=False,
                lane_changed=pre.lane != post.lane,
                terminated=post_crashed,
                truncated=(step == steps_count and not post_crashed),
                decoded_input=(
                    None if is_warmup else ("change to the left lane" if mode == "correct" else "")
                ),
                in_response_window=not is_warmup,
                scene=scene,
            )
        )

    fallbacks = sum(s.safety_fallback for s in steps)
    checks = sum(s.waypoints is not None for s in steps)
    return EpisodeRun(
        mode=mode,
        env_seed=100001,
        horizon=30,
        dt=0.2,
        requested_text="Switch to the left lane",
        requested_instruction="LANE_LEFT",
        input_text="Switch to the left lane" if mode == "correct" else "",
        input_instruction="LANE_LEFT" if mode == "correct" else None,
        canonical_decoded="change to the left lane" if mode == "correct" else "",
        validator_accepted=True,
        validator_reason="OK",
        issue_step=6,
        metrics={
            "followed": followed,
            "crashed": crashed,
            "steps_survived": len(steps),
            "lane_changes": sum(s.lane_changed for s in steps),
            "off_road_steps": 0,
            "distance_m": 36.0,
            "final_speed_mps": steps[-1].post_ego.speed,
            "final_lane": steps[-1].post_ego.lane,
            "fallback_count": fallbacks,
            "safety_checks": checks,
        },
        steps=steps,
    )


def test_resolve_checkpoint_path_accepts_relative_and_rejects_urls(tmp_path: Path):
    ckpt = tmp_path / "hwil-phase10" / "best.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"stub")

    resolved = resolve_checkpoint_path("hwil-phase10/best.pt", backup_root=tmp_path)
    assert resolved == ckpt.resolve()

    with pytest.raises(ValueError, match="Remote URL downloads are disabled"):
        resolve_checkpoint_path("https://example.com/best.pt", backup_root=tmp_path)

    with pytest.raises(FileNotFoundError, match="MyDrive/hwil-phase10-backup"):
        resolve_checkpoint_path("missing/best.pt", backup_root=tmp_path)


def test_validate_phase10_checkpoint_checks_model_and_tokenizer():
    valid = {
        "model_class": "PixelPolicy",
        "model_config": {"model": {"type": "pixels_speed", "language": True}},
        "tokenizer": {"version": WordTokenizer.CANONICAL_VERSION},
        "normalization_stats": {},
        "run_config": {"seed": 0},
        "data_version": "v2-pixels",
        "best_epoch": 35,
        "git": {"commit": "6c891f4"},
    }
    meta = validate_phase10_checkpoint(valid)
    assert meta["training_seed"] == 0
    assert meta["best_epoch"] == 35
    assert meta["is_canonical_tokenizer"] is True

    non_language = {
        **valid,
        "model_config": {"model": {"type": "pixels_speed", "language": False}},
    }
    with pytest.raises(ValueError, match="pixels_speed language checkpoint"):
        validate_phase10_checkpoint(non_language)


def test_summary_tables_and_side_by_side_visual_artifacts(tmp_path: Path):
    correct_run = _synthetic_run(mode="correct", followed=True, crashed=False, steps_count=8)
    empty_run = _synthetic_run(mode="empty", followed=False, crashed=True, steps_count=7)

    assert fallback_reason_counts(correct_run) == {"INFEASIBLE_ACCEL": 1}
    assert fallback_reason_counts(empty_run) == {}
    assert [s.step for s in select_waypoint_steps(correct_run)] == [6, 8]

    summary = format_outcome_summary(correct_run, empty_run)
    assert "Maneuver completed" in summary
    assert "YES" in summary and "NO" in summary
    assert "INFEASIBLE_ACCEL=1" in summary

    step_table = format_step_safety_table(correct_run, empty_run)
    assert "INFEASIBLE_ACCEL" in step_table
    assert "(ended)" in step_table

    gif_path = tmp_path / "paired.gif"
    n_frames = render_side_by_side_gif(correct_run, empty_run, gif_path, fps=5.0)
    assert n_frames == 8
    with Image.open(gif_path) as img:
        assert img.format == "GIF"
        assert img.n_frames == 8

    diag_path = tmp_path / "diagnostics.png"
    save_diagnostics_figure(correct_run, empty_run, diag_path)
    assert diag_path.is_file() and diag_path.stat().st_size > 0


def test_show_parser_canonicalization_maps_paraphrases_and_rejects_oov():
    train_phrases = {
        "KEEP_LANE": ["Keep your lane"],
        "LANE_LEFT": ["Change to the left lane"],
        "LANE_RIGHT": ["Change to the right lane"],
        "SPEED_UP": ["Speed up"],
        "SLOW_DOWN": ["Slow down"],
    }
    held_out = {
        "KEEP_LANE": ["Stay in your lane"],
        "LANE_LEFT": ["Switch to the left lane", "Move one lane to the left"],
        "LANE_RIGHT": ["Switch to the right lane"],
        "SPEED_UP": ["Raise your speed"],
        "SLOW_DOWN": ["Lower your speed", "Reduce the speed"],
    }
    tokenizer = WordTokenizer.fit(train_phrases, max_length=12).with_canonical_commands(
        train_phrases
    )
    checkpoint = {
        "tokenizer": tokenizer.to_dict(),
        "run_config": {
            "language": {
                "annotations": {
                    "paraphrases": {"train": train_phrases, "held_out": held_out},
                    "validator": {},
                }
            }
        },
    }
    text = show_parser_canonicalization(checkpoint)
    assert "word-canonical-v1" in text
    assert "change to the left lane" in text
    assert "OUT_OF_VOCAB" in text


def test_phase10_notebook_has_clean_outputs_offscreen_driver_and_valid_imports():
    notebooks_dir = Path(__file__).resolve().parents[1] / "notebooks"
    notebook = json.loads((notebooks_dir / "demo_phase10_colab.ipynb").read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4

    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    markdown_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "markdown"]
    assert len(code_cells) == 4
    assert markdown_cells

    for cell in code_cells:
        assert cell["outputs"] == []
        assert cell["execution_count"] is None

    joined_code = "\n".join("".join(cell["source"]) for cell in code_cells)
    joined_markdown = "\n".join("".join(cell["source"]) for cell in markdown_cells)
    assert '"SDL_VIDEODRIVER": "offscreen"' in joined_code
    assert "MyDrive/hwil-phase10-backup" in joined_code
    assert "urlopen" not in joined_code
    assert "results/language_pixels_v2.md" in joined_markdown
    assert "bộ phân tích dựa trên luật" in joined_markdown

    sources = ["".join(cell["source"]) for cell in code_cells]
    sources.append((notebooks_dir / "demo_phase10.py").read_text(encoding="utf-8"))
    for source in sources:
        for statement in ast.walk(ast.parse(source)):
            if isinstance(statement, ast.Import):
                for name in statement.names:
                    if name.name == "hwil" or name.name.startswith("hwil."):
                        import_module(name.name)
            elif isinstance(statement, ast.ImportFrom):
                module = statement.module or ""
                if module != "hwil" and not module.startswith("hwil."):
                    continue
                loaded = import_module(module)
                for name in statement.names:
                    assert hasattr(loaded, name.name), f"{module}.{name.name} does not exist"
