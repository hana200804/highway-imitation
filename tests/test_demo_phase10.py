"""Fast unit tests for Phase 10 Colab demo helpers (no simulator rollouts)."""

from __future__ import annotations

import ast
import json
from importlib import import_module
from io import BytesIO
from pathlib import Path
from random import Random

import numpy as np
import pytest
from PIL import Image

from hwil.config import load_inherited_config
from hwil.controller import ControlCommand
from hwil.dataset import Normalizer
from hwil.eval import EgoSnapshot, Step, StepTelemetry, load_eval_config
from hwil.language import WordTokenizer
from hwil.maneuver_diagnostics import TracingInstructionSource
from hwil.replay_plot import FRAME_HEIGHT_PX, FRAME_WIDTH_PX, SceneFrame, SceneRecorder, VehicleBox
from notebooks.demo_phase10 import (
    EpisodeRun,
    StepRecord,
    fallback_reason_counts,
    format_outcome_summary,
    format_step_safety_table,
    main,
    render_side_by_side_frame,
    render_side_by_side_gif,
    resolve_checkpoint_path,
    run_paired_comparison,
    run_single_episode,
    save_diagnostics_figure,
    select_waypoint_steps,
    show_parser_canonicalization,
    validate_phase10_checkpoint,
)
from scripts import phase10_release

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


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
            post_ego=VehicleBox(
                x=post.position_x,
                y=post.position_y,
                heading=0.0,
                speed=post.speed,
                length=5.0,
                width=2.0,
                crashed=post_crashed,
            ),
            neighbors=(
                VehicleBox(
                    x=pre.position_x + 20.0,
                    y=8.0,
                    heading=0.0,
                    speed=21.0,
                    length=5.0,
                    width=2.0,
                    crashed=post_crashed,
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


def _eval_config_and_checkpoint() -> tuple[dict, dict, Normalizer]:
    eval_cfg = load_inherited_config(CONFIGS / "eval_language_pixels_v2.yaml")
    eval_cfg.update(load_eval_config(CONFIGS / eval_cfg["eval_config"]))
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
    obs = eval_cfg["traffic_envs"]["normal"]["config"]["observation"]
    checkpoint = {
        "model_class": "PixelPolicy",
        "model_config": {
            "model": {"type": "pixels_speed", "language": True},
            "sequence": dict(eval_cfg["sequence"]),
        },
        "tokenizer": tokenizer.to_dict(),
        "normalization_stats": normalizer.to_dict(),
        "run_config": {
            "seed": 0,
            "env": {
                "config": {
                    "observation": {**obs, "observation_shape": list(obs["observation_shape"])}
                }
            },
            "language": {
                "annotations": {
                    "paraphrases": {"train": train_phrases, "held_out": held_out},
                    "validator": {},
                }
            },
        },
        "data_version": "v2-pixels",
        "best_epoch": 35,
        "git": {"commit": "6c891f4"},
    }
    return eval_cfg, checkpoint, normalizer


def test_resolve_checkpoint_path_accepts_relative_and_rejects_urls(tmp_path: Path):
    ckpt = tmp_path / "hwil-phase10" / "best.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"stub")

    resolved = resolve_checkpoint_path("hwil-phase10/best.pt", backup_root=tmp_path)
    assert resolved == ckpt.resolve()

    with pytest.raises(ValueError, match="must not be empty"):
        resolve_checkpoint_path("   ", backup_root=tmp_path)

    with pytest.raises(ValueError, match="Remote URL downloads are disabled"):
        resolve_checkpoint_path("https://example.com/best.pt", backup_root=tmp_path)

    with pytest.raises(ValueError, match="Remote URL downloads are disabled"):
        resolve_checkpoint_path("hwil-phase10/best.pt", backup_root="https://example.com/backup")

    with pytest.raises(ValueError, match="Remote URL downloads are disabled"):
        resolve_checkpoint_path(
            "hwil-phase10/best.pt", backup_root=Path("https://example.com/backup")
        )

    with pytest.raises(FileNotFoundError, match="MyDrive/hwil-phase10-backup"):
        resolve_checkpoint_path("missing/best.pt", backup_root=tmp_path)


def test_validate_phase10_checkpoint_checks_model_sequence_and_observation():
    eval_cfg, valid, _ = _eval_config_and_checkpoint()
    meta = validate_phase10_checkpoint(valid, eval_config=eval_cfg)
    assert meta["training_seed"] == 0
    assert meta["best_epoch"] == 35
    assert meta["is_canonical_tokenizer"] is True

    non_language = {
        **valid,
        "model_config": {
            **valid["model_config"],
            "model": {"type": "pixels_speed", "language": False},
        },
    }
    with pytest.raises(ValueError, match="pixels_speed language checkpoint"):
        validate_phase10_checkpoint(non_language, eval_config=eval_cfg)

    bad_seq = {
        **valid,
        "model_config": {
            **valid["model_config"],
            "sequence": {**eval_cfg["sequence"], "history_frames": 3},
        },
    }
    with pytest.raises(ValueError, match="sequence config"):
        validate_phase10_checkpoint(bad_seq, eval_config=eval_cfg)

    bad_obs = {
        **valid,
        "run_config": {
            **valid["run_config"],
            "env": {
                "config": {
                    "observation": {
                        **valid["run_config"]["env"]["config"]["observation"],
                        "observation_shape": [80, 32],
                    }
                }
            },
        },
    }
    with pytest.raises(ValueError, match="observation does not match"):
        validate_phase10_checkpoint(bad_obs, eval_config=eval_cfg)


def test_run_single_episode_wiring_and_override(monkeypatch):
    import hwil.maneuver_diagnostics as md

    eval_cfg, checkpoint, normalizer = _eval_config_and_checkpoint()
    dummy_model = object()
    calls: list[dict] = []

    def fake_evaluate_episode(cfg, seed, policy, *, instruction_source, hook, step_observer):
        calls.append(
            {
                "cfg": cfg,
                "seed": seed,
                "policy": policy,
                "instruction_source": instruction_source,
                "hook": hook,
            }
        )
        ego = EgoSnapshot(24.0, 2, 0.0, 0.0, 50.0, 8.0, True, False)
        step_observer(
            StepTelemetry(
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
        )
        return {
            "followed": None,
            "crashed": False,
            "steps_survived": 1,
            "lane_changes": 0,
            "off_road_steps": 0,
            "distance_m": 4.8,
            "final_speed_mps": 24.0,
            "final_lane": 2,
            "fallback_count": 0,
            "safety_checks": 0,
        }

    monkeypatch.setattr(md, "evaluate_episode", fake_evaluate_episode)

    run = run_single_episode(
        eval_cfg,
        checkpoint,
        dummy_model,  # type: ignore[arg-type]
        normalizer,
        env_seed=100001,
        mode="correct",
        instruction_text="Switch to the left lane",
    )
    assert len(calls) == 1
    call = calls[0]
    assert call["seed"] == 100001
    assert isinstance(call["instruction_source"], TracingInstructionSource)
    assert call["instruction_source"].inner.mode == "correct"
    expected_draw_seed = eval_cfg["ablation_seed"] + 100001
    assert call["instruction_source"].inner.rng.getstate() == Random(expected_draw_seed).getstate()
    assert call["instruction_source"].inner.source(None) == "Switch to the left lane"
    assert isinstance(call["hook"], SceneRecorder)
    assert len(run.steps) == 1
    assert run.steps[0].safety_reason == "WARMUP"

    with pytest.raises(ValueError, match="Expected mode"):
        run_single_episode(
            eval_cfg,
            checkpoint,
            dummy_model,  # type: ignore[arg-type]
            normalizer,
            env_seed=100001,
            mode="random",
        )


def test_run_paired_comparison_uses_same_env_seed_and_draw_seed(monkeypatch):
    import hwil.maneuver_diagnostics as md

    eval_cfg, checkpoint, normalizer = _eval_config_and_checkpoint()
    recorded: list[tuple[int, str, object, int]] = []

    def fake_evaluate_episode(cfg, seed, policy, *, instruction_source, hook, step_observer):
        del cfg, policy, hook, step_observer
        inner = instruction_source.inner
        source_seed = inner.source.keywords["seed"]
        recorded.append((seed, inner.mode, inner.rng.getstate(), source_seed))
        return {
            "followed": inner.mode == "correct",
            "crashed": False,
            "steps_survived": 0,
            "lane_changes": 0,
            "off_road_steps": 0,
            "distance_m": 0.0,
            "final_speed_mps": 24.0,
            "final_lane": 2,
            "fallback_count": 0,
            "safety_checks": 0,
        }

    monkeypatch.setattr(md, "evaluate_episode", fake_evaluate_episode)
    correct_run, empty_run = run_paired_comparison(
        eval_cfg,
        checkpoint,
        object(),  # type: ignore[arg-type]
        normalizer,
        env_seed=100001,
    )
    expected_draw_seed = eval_cfg["ablation_seed"] + 100001
    expected_state = Random(expected_draw_seed).getstate()
    assert recorded == [
        (100001, "correct", expected_state, expected_draw_seed),
        (100001, "empty", expected_state, expected_draw_seed),
    ]
    assert correct_run.mode == "correct" and empty_run.mode == "empty"
    assert correct_run.env_seed == empty_run.env_seed == 100001


def test_main_writes_summary_json_with_repo_commit_and_artifacts(
    tmp_path: Path, monkeypatch, capsys
):
    import notebooks.demo_phase10 as demo

    _, checkpoint, _ = _eval_config_and_checkpoint()
    ckpt_path = tmp_path / "backup" / "seed0" / "best.pt"
    ckpt_path.parent.mkdir(parents=True)
    ckpt_path.write_bytes(b"fake-checkpoint-bytes")

    correct_run = _synthetic_run(mode="correct", followed=True, crashed=False, steps_count=6)
    empty_run = _synthetic_run(mode="empty", followed=False, crashed=True, steps_count=6)

    monkeypatch.setattr(demo, "load_checkpoint", lambda _p: (object(), checkpoint))
    monkeypatch.setattr(demo, "run_paired_comparison", lambda *a, **kw: (correct_run, empty_run))
    monkeypatch.setattr(
        demo, "_resolve_repo_git", lambda _repo=None: {"commit": "deadbeef1234", "dirty": False}
    )

    out_dir = tmp_path / "out"
    main(
        [
            "--checkpoint",
            "seed0/best.pt",
            "--backup-root",
            str(tmp_path / "backup"),
            "--eval-config",
            str(CONFIGS / "eval_language_pixels_v2.yaml"),
            "--seed",
            "100001",
            "--instruction",
            "",
            "--out-dir",
            str(out_dir),
        ]
    )

    stdout = capsys.readouterr().out
    assert "Repo commit: deadbeef1234" in stdout
    assert (out_dir / "side_by_side_replay.gif").is_file()
    assert (out_dir / "side_by_side_diagnostics.png").is_file()

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["repo_commit"] == "deadbeef1234"
    assert summary["repo_dirty"] is False
    assert summary["env_seed"] == 100001
    assert summary["instruction_override"] == ""
    assert summary["gif_frames"] == 6
    assert summary["correct"]["followed"] is True
    assert summary["correct"]["crashed"] is False
    assert summary["correct"]["fallback_reasons"] == {"INFEASIBLE_ACCEL": 1}
    assert summary["empty"]["followed"] is False
    assert summary["empty"]["crashed"] is True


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

    frame = render_side_by_side_frame(correct_run, empty_run, 6)
    assert frame.shape == (FRAME_HEIGHT_PX, FRAME_WIDTH_PX * 2 + 4, 3)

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
    cell2_code = "".join(code_cells[1]["source"])
    cell3_code = "".join(code_cells[2]["source"])
    cell4_code = "".join(code_cells[3]["source"])

    assert "PINNED_COMMIT" not in joined_code
    assert 'REPO_REF = os.environ.get("HWIL_DEMO_REF", "main")' in joined_code
    assert "except ModuleNotFoundError:" in cell2_code
    assert "CHECKPOINT_REL_PATH" in cell2_code and "urlparse" not in cell2_code
    assert '"fetch"' in cell3_code and cell3_code.index('"fetch"') < cell3_code.index('"checkout"')
    assert '"--allow-existing"' in cell3_code
    assert 'sys.platform.startswith("linux")' in cell3_code
    assert 'ENV["SDL_VIDEODRIVER"] = "offscreen"' in cell3_code
    assert "if INSTRUCTION_OVERRIDE is not None:" in cell4_code
    assert '"download", "--url", RELEASE_URL' in cell4_code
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


def test_notebook_release_and_local_sources_skip_google_drive(monkeypatch, tmp_path):
    notebook_path = CONFIGS.parent / "notebooks" / "demo_phase10_colab.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    cells = {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"]}
    monkeypatch.setenv("HWIL_PHASE10_RELEASE_URL", "https://project.example/exp24.pt")
    monkeypatch.delenv("HWIL_PHASE10_LOCAL_CHECKPOINT", raising=False)

    def unexpected_drive_lookup(*args):
        pytest.fail("A release asset or local file must skip Drive discovery")

    monkeypatch.setattr("importlib.util.find_spec", unexpected_drive_lookup)
    state = {}
    exec(cells["config"], state)
    exec(cells["mount-drive"], state)

    monkeypatch.delenv("HWIL_PHASE10_RELEASE_URL")
    exec(cells["config"], state)
    assert state["RELEASE_URL"].endswith("/releases/download/exp24-demo/exp24-seed0-best.pt")
    exec(cells["mount-drive"], state)

    source = tmp_path / "custom.pt"
    source.touch()
    monkeypatch.setenv("HWIL_PHASE10_LOCAL_CHECKPOINT", str(source))
    exec(cells["config"], state)
    exec(cells["mount-drive"], state)


def test_release_download_verifies_before_install_and_reuses_cache(monkeypatch, tmp_path):
    source = tmp_path / "expected.pt"
    source.write_bytes(b"release bytes")
    digest = phase10_release.file_sha256(source)
    output = tmp_path / "cache" / "best.pt"

    class Opener:
        payload = b"corrupt download"
        calls = 0

        def open(self, url, *, timeout):
            assert url == "https://project.example/exp24.pt"
            assert timeout > 0
            self.calls += 1
            return BytesIO(self.payload)

    opener = Opener()
    monkeypatch.setattr(phase10_release, "build_opener", lambda *args: opener)
    url = "https://project.example/exp24.pt"
    output.parent.mkdir()
    output.write_bytes(b"stale cache")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        phase10_release.download_checkpoint(url, digest, output)
    assert output.read_bytes() == b"stale cache"
    assert list(output.parent.iterdir()) == [output]

    opener.payload = source.read_bytes()
    assert phase10_release.download_checkpoint(url, digest, output) == output
    assert output.read_bytes() == source.read_bytes()
    assert phase10_release.download_checkpoint(url, digest.upper(), output) == output
    assert opener.calls == 2

    with pytest.raises(ValueError, match="HTTPS"):
        phase10_release.download_checkpoint(url.replace("https", "http"), digest, output)
    with pytest.raises(ValueError, match="64 hexadecimal"):
        phase10_release.download_checkpoint(url, "bad digest", output)
