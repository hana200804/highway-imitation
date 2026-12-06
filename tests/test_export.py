import json
from pathlib import Path

import numpy as np
import pytest
import torch

from hwil.data import collect_episode
from hwil.dataset import Normalizer, WindowDataset, compute_file_sha256
from hwil.export import (
    CONTRACT_VERSION,
    PredictionInputError,
    PredictionReason,
    Predictor,
    export_release,
)
from hwil.models import build_model
from hwil.train import load_checkpoint, load_training_config
from hwil.transforms import ego_to_world, vectors_ego_to_world

_CONFIGS = Path(__file__).resolve().parents[1] / "configs"
_FIELDS = ("t", "ego", "neighbors", "neighbor_mask")


@pytest.fixture(scope="module", autouse=True)
def torch_threads():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.fixture(scope="module")
def episode():
    config = load_training_config(
        _CONFIGS / "model_mlp.yaml",
        {"env": {"config": {"duration": 4, "vehicles_count": 5}}},
    )
    return collect_episode(config, seed=1).arrays


@pytest.fixture(scope="module", params=["mlp", "transformer"])
def packaged(request, episode, tmp_path_factory):
    root = tmp_path_factory.mktemp(request.param)
    config = load_training_config(_CONFIGS / f"model_{request.param}.yaml")
    dataset = WindowDataset([episode])
    normalizer = Normalizer.fit(dataset, data_version="v1", split_file_sha256="a" * 64)
    dataset.with_normalizer(normalizer)
    with torch.random.fork_rng():
        torch.manual_seed(3)
        model = build_model(config)
    checkpoint = root / "best.pt"
    torch.save(
        {
            "run_config": config,
            "model_config": {key: config[key] for key in ("model", "sequence")},
            "model_class": type(model).__name__,
            "model_state_dict": model.state_dict(),
            "normalization_stats": normalizer.to_dict(),
            "split_file_sha256": normalizer.split_file_sha256,
            "data_version": "v1",
            "git": {"commit": "b" * 40},
        },
        checkpoint,
    )
    export_release(checkpoint, root / "release")
    return checkpoint, root / "release", dataset


def recorded_history(episode):
    return {key: episode[key][2:7].copy() for key in _FIELDS}


def test_predict_matches_offline_recorded_window_and_uses_last_frame(packaged, episode):
    checkpoint, release, dataset = packaged
    predictor = Predictor(release)
    history = recorded_history(episode)
    timestamp = history["t"][-1]
    expected_sample = dataset[2]
    with torch.inference_mode():
        model, _ = load_checkpoint(checkpoint)
        inputs = {
            key: expected_sample[key].unsqueeze(0) for key in ("ego_hist", "nbr_hist", "nbr_mask")
        }
        expected = dataset.normalizer.denormalize_target(model(inputs)[0]).numpy()

    result = predictor.predict(history, instruction="Move left", now=timestamp + 0.125)
    assert result.accepted and result.reason == PredictionReason.OK
    assert result.timestamp == timestamp
    assert result.observation_age_s == pytest.approx(0.125)
    assert result.latency_ms > 0
    assert result.waypoints.shape == (10, 2)
    assert result.waypoints.dtype == np.float32
    np.testing.assert_array_equal(result.waypoints, expected)
    batch, _, _ = predictor.prepare_batch(history, timestamp)
    for key, values in batch.items():
        torch.testing.assert_close(values, inputs[key], rtol=0, atol=0)
    np.testing.assert_array_equal(
        Predictor(release).predict(history, now=timestamp).waypoints, result.waypoints
    )

    # A rigid transform of all world states preserves the ego-relative output.
    for name, columns in (("ego", slice(4, 6)), ("neighbors", slice(3, 5))):
        states = history[name].astype(np.float64)
        states[..., :2] = ego_to_world(states[..., :2], [100, -45], 0.8)
        states[..., 2] += 0.8
        states[..., columns] = vectors_ego_to_world(states[..., columns], 0.8)
        history[name] = states
    frames = [{key: history[key][index] for key in _FIELDS} for index in range(5)]
    records = np.empty(
        5, dtype=[(key, value.dtype, value.shape[1:]) for key, value in history.items()]
    )
    for key, value in history.items():
        records[key] = value
    for observations in (frames, np.asarray(frames, dtype=object), records):
        rotated = predictor.predict(observations, now=timestamp)
        assert rotated.accepted
        np.testing.assert_allclose(rotated.waypoints, expected, atol=1e-5, rtol=1e-6)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"t": [0, 0.2, 0.4, 0.6]}, PredictionReason.WRONG_HISTORY_LENGTH),
        ({"ego": np.zeros((5, 5))}, PredictionReason.BAD_SHAPE),
        ({"neighbors": np.zeros((5, 7, 5))}, PredictionReason.BAD_SHAPE),
        ({"neighbor_mask": np.zeros((5, 8, 1), dtype=bool)}, PredictionReason.BAD_SHAPE),
        ({"neighbor_mask": np.zeros((5, 8))}, PredictionReason.BAD_DTYPE),
        ({"ego": np.full((5, 6), "invalid")}, PredictionReason.BAD_DTYPE),
        ({"ego": np.full((5, 6), np.nan)}, PredictionReason.NON_FINITE),
        ({"neighbors": np.full((5, 8, 5), np.inf)}, PredictionReason.NON_FINITE),
        ({"t": [0, 0.2, 0.4, 0.6, np.nan]}, PredictionReason.NON_FINITE),
        ({"t": [0, 0.2, 0.4, 0.4, 0.6]}, PredictionReason.NON_MONOTONIC_TIMESTAMPS),
        ({"t": [0, 0.2, 0.4, 0.3, 0.6]}, PredictionReason.NON_MONOTONIC_TIMESTAMPS),
        ({"t": [0, 0.2, 0.4, 0.7, 0.9]}, PredictionReason.BAD_TIMESTEP),
        ({"t": [0, 0.1, 0.2, 0.3, 0.4]}, PredictionReason.BAD_TIMESTEP),
        ({"now": np.nan}, PredictionReason.INVALID_CLOCK),
        ({"now": 0.0}, PredictionReason.FUTURE_TIMESTAMP),
        ({"now": 10.0}, PredictionReason.STALE_INPUT),
    ],
)
def test_invalid_history_returns_explicit_rejection(packaged, episode, change, reason):
    _, release, _ = packaged
    predictor = Predictor(release)
    history = recorded_history(episode)
    now = change.get("now", float(history["t"][-1]))
    history.update({key: value for key, value in change.items() if key != "now"})
    result = predictor.predict(history, now=now)
    assert not result.accepted
    assert result.reason == reason
    assert result.waypoints is None
    assert result.detail
    assert result.latency_ms >= 0
    with pytest.raises(PredictionInputError) as exc:
        predictor.prepare_batch(history, now)
    assert exc.value.reason == reason
    if reason in (PredictionReason.STALE_INPUT, PredictionReason.FUTURE_TIMESTAMP):
        assert result.timestamp == history["t"][-1]
        assert result.observation_age_s == pytest.approx(now - result.timestamp)


def test_default_clock_and_tolerance(packaged, episode, monkeypatch):
    _, release, _ = packaged
    predictor = Predictor(release, max_age_s=0.25, dt_tolerance_s=0.002)
    history = recorded_history(episode)
    history["t"][2] += 0.0015
    timestamp = history["t"][-1]
    monkeypatch.setattr("hwil.export.time", lambda: timestamp + 0.125)
    result = predictor.predict(history)
    assert result.accepted
    assert result.observation_age_s == pytest.approx(0.125)
    assert predictor.predict(history, now=timestamp + 0.25).accepted
    assert predictor.predict(history, now=timestamp + 0.251).reason == PredictionReason.STALE_INPUT


def test_manifest_hashes_tokenizer_and_torchscript(packaged, episode, tmp_path):
    checkpoint, release, _ = packaged
    manifest = json.loads((release / "manifest.json").read_text())
    assert manifest["io_contract_version"] == CONTRACT_VERSION
    assert manifest["git_commit"] == "b" * 40
    assert manifest["data_version"] == "v1"
    assert manifest["split_file_sha256"] == "a" * 64
    assert not manifest["has_tokenizer"]
    assert json.loads((release / "tokenizer.json").read_text()) == {"available": False}
    assert manifest["torchscript"] == "traced"
    assert {path.name for path in release.iterdir()} == manifest["files"].keys() | {"manifest.json"}
    for name, digest in manifest["files"].items():
        assert compute_file_sha256(release / name) == digest
    predictor = Predictor(release)
    assert manifest["num_parameters"] == sum(p.numel() for p in predictor.model.parameters())
    batch, _, _ = predictor.prepare_batch(recorded_history(episode), episode["t"][6])
    scripted = torch.jit.load(str(release / "model.torchscript.pt"))
    with torch.inference_mode():
        torch.testing.assert_close(scripted(batch), predictor.model(batch))

    # Put an optional tokenizer next to a copy of the checkpoint.
    moved = tmp_path / "best.pt"
    moved.write_bytes(checkpoint.read_bytes())
    sidecar = moved.with_name("tokenizer.json")
    sidecar.write_text('{"version":"word-v1"}\n')
    new_manifest = export_release(moved, tmp_path / "release")
    copy = new_manifest.with_name("tokenizer.json")
    assert copy.read_bytes() == sidecar.read_bytes()
    assert json.loads(new_manifest.read_text())["has_tokenizer"]
    copy.write_text("{}")
    with pytest.raises(ValueError, match="SHA-256.*tokenizer"):
        Predictor(new_manifest.parent)


def test_untraceable_export_keeps_eager_release(packaged, tmp_path, monkeypatch):
    checkpoint, _, _ = packaged
    out = tmp_path / "release"
    export_release(checkpoint, out)
    assert (out / "model.torchscript.pt").is_file()

    def fail_trace(*args, **kwargs):
        raise torch.jit.TracingCheckError("simulated trace mismatch", None)

    monkeypatch.setattr("hwil.export.torch.jit.trace", fail_trace)
    export_release(checkpoint, out)
    predictor = Predictor(out)
    assert predictor.manifest["torchscript"] == "unavailable"
    assert not (out / "model.torchscript.pt").exists()


@pytest.mark.filterwarnings("ignore:torch.ao.quantization is deprecated:DeprecationWarning")
def test_quantized_predictor_loads_and_runs(packaged, episode, tmp_path):
    checkpoint, _, _ = packaged
    release = tmp_path / "quantized"
    export_release(checkpoint, release, quantize=True)
    predictor = Predictor(release)
    assert predictor.manifest["quantization"] == "dynamic-qint8"
    assert any(
        isinstance(layer, torch.ao.nn.quantized.dynamic.Linear)
        for layer in predictor.model.modules()
    )
    history = recorded_history(episode)
    result = predictor.predict(history, now=history["t"][-1])
    assert result.accepted and result.waypoints.shape == (10, 2)
    assert np.isfinite(result.waypoints).all()
    again = Predictor(release).predict(history, now=history["t"][-1])
    np.testing.assert_array_equal(result.waypoints, again.waypoints)
