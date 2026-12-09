import csv
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from hwil.dataset import build_splits_and_normalizer, compute_file_sha256, load_dataset_config
from hwil.eval import load_eval_config
from hwil.models import MLPPolicy, PixelPolicy
from hwil.open_loop import ConstantVelocityPolicy, score_checkpoint
from hwil.pixels import PIXEL_POLICY_TYPES, PIXEL_SPEED_POLICY
from hwil.split import load_split, parse_episode_int_id, save_split
from hwil.train import load_checkpoint
from scripts.eval_closed_loop import _validate_checkpoints

ROOT = Path(__file__).resolve().parents[1]


def test_constant_velocity_uses_latest_ego_frame_velocity():
    model = ConstantVelocityPolicy(prediction_steps=3, dt=0.2)
    ego = torch.full((2, 5, 6), 50.0)
    ego[:, -1, 4:6] = torch.tensor([[20.0, -5.0], [10.0, 5.0]])

    actual = model({"ego_hist": ego})

    expected = torch.tensor(
        [[[4.0, -1.0], [8.0, -2.0], [12.0, -3.0]], [[2.0, 1.0], [4.0, 2.0], [6.0, 3.0]]]
    )
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    ("model_name", "version", "model_class"),
    [
        ("mlp", "v1", MLPPolicy),
        ("pixels", "v1-pixels", PixelPolicy),
        ("pixels_speed", "v1-pixels", PixelPolicy),
        ("pixels_v2", "v2-pixels", PixelPolicy),
    ],
)
def test_train_and_evaluate_cli_on_four_episodes(tmp_path, model_name, version, model_class):
    expanded = version == "v2-pixels"
    model_type = "pixels" if expanded else model_name
    data_root = tmp_path / "data"
    version_dir = data_root / "datasets" / version
    version_dir.mkdir(parents=True)
    dataset_config = {
        "v1": "dataset_v1.yaml",
        "v1-pixels": "dataset_pixels_v1.yaml",
        "v2-pixels": "dataset_pixels_v2.yaml",
    }[version]
    config = load_dataset_config(ROOT / "configs" / dataset_config)
    config["dataset"]["fractions"] = [0.5, 0.25, 0.25]
    episodes = []
    steps = np.arange(18)
    for index in range(4):
        episode_id = f"episode_{index:06d}"
        filename = f"{episode_id}.npz"
        speed = 20 + index
        ego = np.zeros((len(steps), 6), dtype=np.float32)
        ego[:, 0] = steps * speed * 0.2
        ego[:, 3:5] = speed
        inputs = {}
        if model_type in PIXEL_POLICY_TYPES:
            inputs["pixels"] = np.random.default_rng(index).integers(
                0, 256, (len(steps), 160, 64), dtype=np.uint8
            )
        np.savez_compressed(
            version_dir / filename,
            t=(steps + 1) * 0.2,
            ego=ego,
            neighbors=np.zeros((len(steps), 8, 5), dtype=np.float32),
            neighbor_mask=np.zeros((len(steps), 8), dtype=np.bool_),
            **inputs,
        )
        episodes.append({"episode_id": episode_id, "file": filename})
    (version_dir / "metadata.json").write_text(json.dumps({"episodes": episodes}), encoding="utf-8")
    if expanded:
        reference_dir = data_root / "datasets" / "v1-pixels"
        reference_split = {
            name: [entry["episode_id"]]
            for name, entry in zip(("train", "val", "test"), episodes[:3], strict=True)
        }
        reference_path = save_split(reference_split, reference_dir / "splits" / "split.json")
        reference_metadata = reference_dir / "metadata.json"
        reference_metadata.write_text(json.dumps({"config": config}), encoding="utf-8")
        for entry in episodes[:3]:
            (reference_dir / entry["file"]).write_bytes((version_dir / entry["file"]).read_bytes())
    split_info = build_splits_and_normalizer(config, data_root=data_root)
    model_config = tmp_path / "small.yaml"
    model_config.write_text(
        yaml.safe_dump(
            {
                "extends": str(ROOT / "configs" / f"model_{model_name}.yaml"),
                "train": {"epochs": 2, "batch_size": 4, "num_threads": 1},
            }
        ),
        encoding="utf-8",
    )
    env = {**os.environ, "HWIL_DATA_ROOT": str(data_root)}

    def run(script, *args):
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / script), *args],
            env=env,
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(result.stdout)

    runs_dir = data_root / "runs"
    args = ["--config", str(model_config), "--seed", "2"]
    if expanded:
        runs_dir /= "phase10-v2"
        args.extend(("--runs-dir", str(runs_dir)))
    result = run("train.py", *args)
    run_dir = runs_dir / model_type / "seed2"
    checkpoint_path = run_dir / "best.pt"
    model, checkpoint = load_checkpoint(checkpoint_path)
    assert isinstance(model, model_class)
    assert result == json.loads((run_dir / "final_metrics.json").read_text(encoding="utf-8"))
    assert (
        checkpoint["run_config"]["seed"] == checkpoint["run_config"]["dataset"]["loader_seed"] == 2
    )
    assert checkpoint["run_config"]["dataset"]["batch_size"] == 4
    assert checkpoint["split_file_sha256"] == split_info["split_file_sha256"]
    assert checkpoint["normalization_stats"]["split_file_sha256"] == checkpoint["split_file_sha256"]
    assert checkpoint["data_version"] == version
    assert len(checkpoint["git"]["commit"]) == 40
    assert np.isfinite(result["test_ade_m"])
    assert result["train_seconds"] > 0
    with (run_dir / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 2

    if model_type in PIXEL_POLICY_TYPES:
        evaluation = load_eval_config(ROOT / "configs" / f"eval_closed_loop_{model_name}.yaml")
        evaluation["evaluation"]["training_seeds"] = [2]
        assert evaluation["evaluation"]["policies"] == ["expert", model_type]
        provenance = _validate_checkpoints(evaluation, data_root, version_dir, (model_type,))
        assert provenance["split_sha256"] == split_info["split_file_sha256"]

    if model_type == PIXEL_SPEED_POLICY:
        split = load_split(split_info["split_path"], dataset_dir=version_dir)
        speeds = [20 + parse_episode_int_id(ep_id) for ep_id in split["train"]]
        assert model.ego_speed_mean.item() == pytest.approx(np.mean(speeds))
        assert model.ego_speed_std.item() == pytest.approx(np.std(speeds))
    elif model_type == "pixels":
        assert model.waypoint_head.in_features == 64
        assert not any(key.startswith("ego_speed") for key in checkpoint["model_state_dict"])

    Path(split_info["normalizer_path"]).unlink()
    reproduced = run("eval_open_loop.py", "--checkpoint", str(checkpoint_path))
    assert reproduced == pytest.approx({k: result[k] for k in reproduced}, abs=0, rel=0)

    if expanded:
        assert checkpoint["run_config"]["data"]["episodes"] == 1000
        split = load_split(split_info["split_path"], dataset_dir=version_dir)
        assert split.preserve_splits_from == "v1-pixels"
        assert split.reference_split_sha256 == split_info["reference_split_sha256"]
        assert split.reference_split_sha256 == compute_file_sha256(reference_path)
        paired = run(
            "eval_open_loop.py",
            "--checkpoint",
            str(checkpoint_path),
            "--test-data-version",
            "v1-pixels",
        )
        assert paired == {
            "test_data_version": "v1-pixels",
            "test_split_file_sha256": compute_file_sha256(reference_path),
            "test_ade_m": reproduced["test_ade_m"],
            "test_fde_m": reproduced["test_fde_m"],
        }
        for field, value in (
            ("observation_shape", [80, 64]),
            ("scaling", 2.0),
            ("centering_position", [0.5, 0.5]),
        ):
            altered = deepcopy(config)
            altered["env"]["config"]["observation"][field] = value
            reference_metadata.write_text(json.dumps({"config": altered}), encoding="utf-8")
            with pytest.raises(ValueError, match="Reference test observation settings"):
                score_checkpoint(checkpoint_path, data_root, test_data_version="v1-pixels")
        altered = deepcopy(config)
        altered["sequence"]["dt"] = 0.1
        reference_metadata.write_text(json.dumps({"config": altered}), encoding="utf-8")
        with pytest.raises(ValueError, match=r"Reference test sequence\.dt"):
            score_checkpoint(checkpoint_path, data_root, test_data_version="v1-pixels")
        reference_metadata.write_text(json.dumps({"config": config}), encoding="utf-8")

        save_split(reference_split, reference_path, seed=43)
        with pytest.raises(ValueError, match="Reference test split SHA-256"):
            score_checkpoint(checkpoint_path, data_root, test_data_version="v1-pixels")
        leaked_split = {**reference_split, "train": [], "test": reference_split["train"]}
        save_split(leaked_split, reference_path)
        with pytest.raises(ValueError, match="must all be in the checkpoint's test split"):
            score_checkpoint(checkpoint_path, data_root, test_data_version="v1-pixels")
