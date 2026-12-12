import csv
import json
from collections import deque
from copy import deepcopy
from pathlib import Path
from random import Random

import numpy as np
import pytest
import torch

from hwil.config import load_config
from hwil.dagger import DaggerRecorder
from hwil.dagger_run import DaggerRollout
from hwil.data import WorldFrame, collect_episode, load_data_config
from hwil.dataset import Normalizer, WindowDataset, compute_file_sha256
from hwil.eval import build_online_batch, evaluate_episode, held_out_seeds
from hwil.eval_report import write_report
from hwil.models import build_model
from scripts.eval_closed_loop import load_eval_config, run_evaluation

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture(scope="module")
def recorded_episode():
    config = load_data_config(CONFIGS / "data_v1.yaml")
    config["env"]["config"].update(duration=3, vehicles_count=3)
    return collect_episode(config, seed=3).arrays


def test_online_inputs_equal_offline_dataset_at_each_recorded_frame(recorded_episode):
    dataset = WindowDataset([(3, recorded_episode)])
    normalizer = Normalizer.fit(dataset.raw_windows)
    dataset.with_normalizer(normalizer)
    buffer = deque(maxlen=5)

    for t, values in enumerate(
        zip(
            recorded_episode["ego"],
            recorded_episode["neighbors"],
            recorded_episode["neighbor_mask"],
            strict=True,
        )
    ):
        buffer.append(WorldFrame(*values))
        index = t - buffer.maxlen + 1
        if 0 <= index < len(dataset):
            batch = build_online_batch(buffer, normalizer)
            sample = dataset[index]
            assert sample["meta"]["t"] == t
            assert set(batch) == {"ego_hist", "nbr_hist", "nbr_mask"}
            for key, tensor in batch.items():
                torch.testing.assert_close(tensor[0], sample[key], rtol=0, atol=0)


def test_evaluation_seeds_must_be_disjoint_from_collection_even_if_reserved():
    assert list(held_out_seeds(100000, 1, [0, 3])) == [100000]
    with pytest.raises(ValueError, match="overlap"):
        held_out_seeds(100000, 1, [0, 100000])
    with pytest.raises(ValueError, match="seeds >="):
        held_out_seeds(99999, 1, [])


def test_step_observer_uses_the_original_ego_crash_flag_after_replacement():
    config = load_data_config(CONFIGS / "data_v1.yaml")
    config["env"]["config"].update(duration=0.2, vehicles_count=0)
    live_env = None
    telemetry = []

    def capture_env(env):
        nonlocal live_env
        live_env = env

    def replace_ego(trace):
        assert live_env is not None
        replacement = trace.post_env.vehicle
        replacement.crashed = True
        live_env.vehicle = replacement

    result = evaluate_episode(
        config,
        3,
        prepare_env=capture_env,
        step_callback=replace_ego,
        step_observer=telemetry.append,
    )

    (step,) = telemetry
    assert step.post_ego.crashed
    assert step.terminated is False
    assert result["crashed"] is False
    assert step.truncated


def _write_checkpoints(config, root, episode):
    dataset_dir = root / "datasets" / "v1"
    splits = dataset_dir / "splits"
    splits.mkdir(parents=True)
    (dataset_dir / "metadata.json").write_text(json.dumps({"episodes": [{"seed": 3}]}))
    split_path = splits / "split.json"
    split_path.write_text("{}")
    split_hash = compute_file_sha256(split_path)
    dataset = WindowDataset([(3, episode)])
    normalizer = Normalizer.fit(
        dataset.raw_windows, data_version="v1", split_file_sha256=split_hash
    )
    normalizer.save(splits / "normalizer.json")
    for name in ("mlp", "transformer"):
        model_config = {
            "model": load_config(CONFIGS / f"model_{name}.yaml")["model"],
            "sequence": config["sequence"],
        }
        model = build_model(model_config)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        path = root / "runs" / name / "seed0" / "best.pt"
        path.parent.mkdir(parents=True)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "model_class": type(model).__name__,
                "model_config": model_config,
                "data_version": "v1",
                "split_file_sha256": split_hash,
                "normalization_stats": normalizer.to_dict(),
                "run_config": {"data": config["data"], "seed": 0},
            },
            path,
        )


@pytest.mark.smoke
def test_closed_loop_one_seed_six_steps_per_policy_and_traffic(tmp_path, recorded_episode):
    config = deepcopy(load_eval_config(CONFIGS / "eval_closed_loop.yaml"))
    config["evaluation"].update(episodes=1, training_seeds=[0], workers=1)
    for env in config["traffic_envs"].values():
        env["config"].update(duration=1.2, vehicles_count=3)
    data_root, results_dir = tmp_path / "data", tmp_path / "results"
    _write_checkpoints(config, data_root, recorded_episode)

    run_dir = run_evaluation(config, data_root, results_dir)

    with (run_dir / "episodes.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 6
    assert {row["traffic"] for row in rows} == {"normal", "dense"}
    assert {row["seed"] for row in rows} == {"100000"}
    for row in rows:
        assert row["steps_survived"] == "6"
        assert row["crashed"] == "False"
        assert float(row["distance_m"]) > 20
        if row["policy"] == "expert":
            assert row["warmup_steps"] == row["safety_checks"] == row["fallback_count"] == "0"
            assert row["mean_inference_ms"] == ""
        else:
            assert row["warmup_steps"] == "4"
            assert row["safety_checks"] == row["fallback_count"] == row["rejections"] == "2"
            assert float(row["mean_inference_ms"]) > 0
            assert float(row["mean_obs_age_ms"]) >= float(row["mean_inference_ms"])
    assert b"\r" not in (results_dir / "closed_loop_v1.csv").read_bytes()
    markdown = (results_dir / "closed_loop_v1.md").read_text(encoding="utf-8")
    table = [line for line in markdown.splitlines() if line.startswith("|")]
    assert {line.count("|") for line in table} == {10}
    assert (results_dir / "figures" / "closed_loop_v1.png").is_file()


def test_pixel_closed_loop_reports_share_an_output_directory(tmp_path):
    report_paths = set()
    episode = {
        "traffic": "normal",
        "training_seed": 0,
        "crashed": False,
        "distance_m": 10.0,
        "mean_speed_mps": 20.0,
        "mean_abs_jerk_mps3": 0.0,
        "off_road_steps": 0,
        "steps_survived": 1,
        "fallback_count": 0,
        "rejections": 0,
        "safety_checks": 1,
    }
    for policy in ("pixels", "pixels_speed"):
        config = load_eval_config(CONFIGS / f"eval_closed_loop_{policy}.yaml")
        write_report(
            [{**episode, "policy": "expert", "training_seed": None}, {**episode, "policy": policy}],
            tmp_path,
            config,
            "test",
            1.0,
        )
        name = f"closed_loop_v1-pixels_expert-{policy}"
        report_paths.update(
            (
                tmp_path / f"{name}.csv",
                tmp_path / f"{name}.md",
                tmp_path / "figures" / f"{name}.png",
            )
        )
    assert {path for path in tmp_path.rglob("*") if path.is_file()} == report_paths


def test_dagger_hook_retains_each_anchor_without_changing_beta_zero_trajectory(
    tmp_path, recorded_episode
):
    config = load_eval_config(CONFIGS / "eval_closed_loop.yaml")
    env = config["traffic_envs"]["normal"]
    config["env"] = {
        **env,
        "config": {
            **env["config"],
            "duration": 1.2,
            "vehicles_count": 3,
            "action": config["learned_action"],
        },
    }
    base = tmp_path / "datasets" / "v1"
    base.mkdir(parents=True)
    (base / "metadata.json").write_text(json.dumps({"version": "v1", "episodes": [{"seed": 3}]}))
    model = build_model(
        {
            "model": load_config(CONFIGS / "model_mlp.yaml")["model"],
            "sequence": config["sequence"],
        }
    ).eval()
    normalizer = Normalizer.fit(WindowDataset([recorded_episode]))
    recorder = DaggerRecorder(
        tmp_path, iteration=1, beta=0, seeds=[1000], policy_checkpoint="example.pt", relabel_every=2
    )
    hook = DaggerRollout(recorder, Random(0))
    expected = evaluate_episode(config, 1000, (model, normalizer))
    actual = evaluate_episode(config, 1000, (model, normalizer), hook=hook)
    for key in ("distance_m", "steps_survived", "crashed", "fallback_count"):
        assert actual[key] == expected[key]
    arrays = hook.episode.arrays
    np.testing.assert_allclose(arrays["t"], np.arange(7) * 0.2)
    assert arrays["truncated"][-1]
    assert not arrays["expert_future_valid"][1::2].any()
