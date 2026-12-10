"""Tests for the evaluation step callback hook and top-down episode GIF renderer."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from hwil.config import load_config
from hwil.data import collect_episode, load_data_config
from hwil.dataset import Normalizer, WindowDataset
from hwil.eval import StepTrace, evaluate_episode, load_eval_config
from hwil.models import build_model
from hwil.replay_plot import (
    FRAME_HEIGHT_PX,
    FRAME_WIDTH_PX,
    FrameSnapshot,
    SceneRecorder,
    render_snapshot_rgb,
)
from scripts.render_episode import counterfactual_expert_waypoints, main

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
TIMING_KEYS = {"mean_inference_ms", "mean_obs_age_ms"}


@pytest.fixture(scope="module")
def mini_eval_setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("render_eval_data")
    data_cfg = load_data_config(CONFIGS / "data_v1.yaml")
    data_cfg["env"]["config"].update(duration=3, vehicles_count=3)
    episode = collect_episode(data_cfg, seed=3).arrays

    dataset = WindowDataset([(3, episode)])
    normalizer = Normalizer.fit(dataset.raw_windows)

    eval_cfg = load_eval_config(CONFIGS / "eval_closed_loop.yaml")
    for env in eval_cfg["traffic_envs"].values():
        env["config"].update(duration=1.4, vehicles_count=4)

    model_config = {
        "model": load_config(CONFIGS / "model_mlp.yaml")["model"],
        "sequence": eval_cfg["sequence"],
    }
    model = build_model(model_config)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()

    ckpt_path = root / "runs" / "mlp" / "seed0" / "best.pt"
    ckpt_path.parent.mkdir(parents=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_class": type(model).__name__,
            "model_config": model_config,
            "normalization_stats": normalizer.to_dict(),
        },
        ckpt_path,
    )
    return eval_cfg, root, (model, normalizer)


def _deterministic_metrics(metrics: dict) -> dict:
    return {key: value for key, value in metrics.items() if key not in TIMING_KEYS}


@pytest.mark.smoke
@pytest.mark.parametrize("policy_name", ["expert", "mlp"])
def test_step_callback_does_not_change_evaluation_results(mini_eval_setup, policy_name):
    eval_cfg, _, learned_policy = mini_eval_setup
    density = "normal" if policy_name == "expert" else "dense"
    env = eval_cfg["traffic_envs"][density]
    policy = None
    if policy_name == "mlp":
        env = {**env, "config": {**env["config"], "action": eval_cfg["learned_action"]}}
        policy = learned_policy
    run_config = {**eval_cfg, "env": env}
    baseline = evaluate_episode(run_config, seed=100000, policy=policy)
    seen_steps: list[int] = []

    def on_step(trace: StepTrace) -> None:
        seen_steps.append(trace.step)
        start_position = trace.pre_env.vehicle.position.copy()
        expert = counterfactual_expert_waypoints(trace.pre_env, prediction_steps=4)
        assert expert.shape == (4, 2)
        np.testing.assert_array_equal(trace.pre_env.vehicle.position, start_position)
        if policy is None:
            assert trace.safety_reason is None
            assert trace.waypoints is None
            np.testing.assert_allclose(expert[0], trace.post_env.vehicle.position, atol=1e-4)
        elif trace.step == 4:
            assert trace.safety_reason == "WARMUP"
            assert trace.waypoints is None
        else:
            assert trace.safety_reason not in (None, "WARMUP")
            assert trace.waypoints.shape == (10, 2)
            trace.waypoints[:] = 0
        trace.pre_env.vehicle.position[:] = 0
        trace.post_env.vehicle.crashed = True

    hooked = evaluate_episode(
        run_config,
        seed=100000,
        policy=policy,
        step_callback=on_step,
        trace_steps=range(4, 7),
    )
    assert seen_steps == [4, 5, 6]
    assert _deterministic_metrics(hooked) == _deterministic_metrics(baseline)


@pytest.mark.smoke
def test_renderer_produces_n_frames_of_expected_size_for_three_step_smoke(
    tmp_path, monkeypatch, mini_eval_setup
):
    _, data_root, _ = mini_eval_setup
    monkeypatch.setenv("HWIL_DATA_ROOT", str(data_root))

    # Replay six steps and render the last three, spanning warmup and inference.
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    for name in ("base.yaml", "data_v1.yaml", "controller.yaml", "eval_closed_loop.yaml"):
        content = (CONFIGS / name).read_text(encoding="utf-8")
        if name == "base.yaml":
            content = content.replace("vehicles_count: 50", "vehicles_count: 4")
        if name == "data_v1.yaml":
            content = content.replace("duration: 30", "duration: 1.2")
        (cfg_dir / name).write_text(content, encoding="utf-8")

    out_gif = tmp_path / "smoke_3steps.gif"
    main(
        [
            "--config",
            str(cfg_dir / "eval_closed_loop.yaml"),
            "--policy",
            "mlp",
            "--train-seed",
            "0",
            "--env-seed",
            "100000",
            "--density",
            "normal",
            "--start-step",
            "4",
            "--end-step",
            "6",
            "--out",
            str(out_gif),
        ]
    )

    assert out_gif.is_file()
    assert out_gif.stat().st_size > 0
    with Image.open(out_gif) as img:
        assert img.format == "GIF"
        assert img.n_frames == 3
        for idx in range(3):
            img.seek(idx)
            assert img.size == (FRAME_WIDTH_PX, FRAME_HEIGHT_PX)
            rgb = img.convert("RGB")
            assert len(rgb.getcolors(FRAME_WIDTH_PX * FRAME_HEIGHT_PX)) > 5


def test_scene_recorder_captures_post_step_neighbor_crash_and_renders_without_expert():
    def _vehicle(x: float, y: float, speed: float, *, crashed: bool = False) -> SimpleNamespace:
        return SimpleNamespace(
            position=np.array([x, y], dtype=np.float64),
            heading=0.0,
            speed=speed,
            LENGTH=5.0,
            WIDTH=2.0,
            crashed=crashed,
            lane_index=("a", "b", int(round(y / 4.0))),
        )

    ego = _vehicle(50.0, 4.0, 25.0)
    hit_neighbor = _vehicle(56.0, 4.0, 20.0)
    far_neighbor = _vehicle(200.0, 8.0, 22.0)
    lanes = {("a", "b", i): SimpleNamespace(start=(0.0, i * 4.0), width=4.0) for i in range(4)}
    network = SimpleNamespace(
        all_side_lanes=lambda _idx: list(lanes),
        get_lane=lambda idx: lanes[idx],
    )
    env = SimpleNamespace(
        vehicle=ego,
        road=SimpleNamespace(network=network, vehicles=[ego, hit_neighbor, far_neighbor]),
    )

    recorder = SceneRecorder()
    recorder.start(env, seed=100001)
    action = np.array([0.0, 0.0], dtype=np.float32)
    returned = recorder.action(env, action)
    assert returned is action

    # Simulate a collision occurring during env.step(): both ego and neighbor become crashed.
    ego.position = np.array([54.5, 4.0], dtype=np.float64)
    ego.crashed = True
    hit_neighbor.position = np.array([59.0, 4.0], dtype=np.float64)
    hit_neighbor.crashed = True
    recorder.finish(terminated=True, truncated=False)

    assert len(recorder.frames) == 1
    frame = recorder.frames[0]
    assert frame.ego.x == pytest.approx(50.0)
    assert frame.ego.crashed is False
    assert frame.post_ego.x == pytest.approx(54.5)
    assert frame.post_ego.crashed is True
    assert len(frame.neighbors) == 1
    assert frame.neighbors[0].x == pytest.approx(56.0)
    assert frame.neighbors[0].crashed is True

    snap = FrameSnapshot(
        step=6,
        horizon=30,
        time_s=1.2,
        policy_label="Correct | change to the left lane",
        density="normal",
        env_seed=100001,
        lane_centers_y=frame.lane_centers_y,
        lane_width_m=frame.lane_width_m,
        ego=frame.ego,
        post_ego=frame.post_ego,
        post_off_road=False,
        neighbors=frame.neighbors,
        pred_waypoints_world=None,
        expert_waypoints_world=None,
        safety_accepted=None,
        safety_reason="WARMUP",
        cmd_accel=0.0,
        cmd_steer=0.0,
        extra_notes=("NOT FOLLOWED",),
    )
    rgb = render_snapshot_rgb(snap)
    assert rgb.shape == (FRAME_HEIGHT_PX, FRAME_WIDTH_PX, 3)
    assert rgb.dtype == np.uint8
