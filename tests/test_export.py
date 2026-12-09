import json
import signal
from multiprocessing import get_context
from pathlib import Path
from shutil import copytree

import numpy as np
import pytest
import torch
import yaml

from hwil.config import load_config
from hwil.controller import (
    ControlCommand,
    PurePursuitController,
    load_controller_config,
    to_env_action,
)
from hwil.data import collect_episode
from hwil.dataset import Normalizer, WindowDataset, compute_file_sha256
from hwil.export import (
    CONTRACT_VERSION,
    PredictionInputError,
    PredictionReason,
    Predictor,
    export_release,
)
from hwil.language import NeighborState, Scene, WordTokenizer
from hwil.models import MLPPolicy, build_model
from hwil.train import load_checkpoint, load_training_config
from hwil.transforms import ego_to_world, vectors_ego_to_world

_CONFIGS = Path(__file__).resolve().parents[1] / "configs"
_FIELDS = ("t", "ego", "neighbors", "neighbor_mask")
_TOKENIZER = {
    "version": "word-v1",
    "max_length": 4,
    "vocab": {"[PAD]": 0, "[UNK]": 1, "keep": 2, "lane": 3},
}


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
    # Keep the synthetic checkpoint input-dependent and close to a feasible trajectory.
    head = model.network[-1] if isinstance(model, MLPPolicy) else model.waypoint_head
    speed = float(recorded_history(episode)["ego"][-1, 3])
    steps = config["sequence"]
    times = steps["dt"] * np.arange(1, steps["prediction_steps"] + 1)
    waypoints = np.column_stack(((speed + 0.25) * times, times * 0.1))
    normalized = (waypoints - normalizer.target_mean) / normalizer.target_std
    with torch.no_grad():
        head.weight.mul_(0.001)
        head.bias.copy_(torch.from_numpy(normalized.flatten()))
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


@pytest.fixture(scope="module")
def language_release(packaged, tmp_path_factory):
    checkpoint, _, _ = packaged
    _, payload = load_checkpoint(checkpoint)
    config = load_config(_CONFIGS / "language.yaml")
    tokenizer = WordTokenizer.fit(config["paraphrases"]["train"], **config["tokenizer"])
    model_config = payload["model_config"]
    model_config["model"].update(
        language=True,
        instruction_vocab_size=tokenizer.vocab_size,
        instruction_max_length=tokenizer.max_length,
    )
    with torch.random.fork_rng():
        torch.manual_seed(1)
        model = build_model(model_config)
    model.load_state_dict(payload["model_state_dict"], strict=False)
    root = tmp_path_factory.mktemp("language_release")
    checkpoint_path = root / "best.pt"
    torch.save(
        {**payload, "model_state_dict": model.state_dict(), "tokenizer": tokenizer.to_dict()},
        checkpoint_path,
    )
    return export_release(checkpoint_path, root / "packaged").parent


@pytest.mark.parametrize("packaged", ["transformer"], indirect=True)
def test_language_release_predicts_with_a_validated_prefix(language_release, episode):
    predictor = Predictor(language_release)
    assert predictor.manifest["has_tokenizer"]
    assert predictor.manifest["torchscript"] == "unavailable"
    history = recorded_history(episode)
    timestamp = history["t"][-1]
    batch, _, _ = predictor.prepare_batch(history, timestamp)
    assert not batch["instr_mask"].any()
    assert predictor.predict(history, now=timestamp).accepted

    def check_tokens(model, inputs):
        batch = inputs[0]
        tokens, mask = predictor.tokenizer.encode("Keep your lane")
        np.testing.assert_array_equal(batch["instr_tokens"][0], tokens)
        np.testing.assert_array_equal(batch["instr_mask"][0], mask)

    with predictor.model.register_forward_pre_hook(check_tokens):
        result = predictor.predict(
            history,
            instruction="Keep your lane",
            now=timestamp,
            ego_lane_index=1,
            scene=Scene(4, 30.0),
            return_command=True,
        )
    assert result.accepted and result.reason is PredictionReason.OK
    assert result.waypoints.shape == (10, 2)
    assert np.isfinite(result.waypoints).all()
    assert result.command is not None


@pytest.mark.parametrize("packaged", ["transformer"], indirect=True)
@pytest.mark.parametrize(
    ("instruction", "lane", "scene", "reason"),
    [
        ("Keep your lane", None, None, PredictionReason.INVALID_SCENE),
        ("Teleport now", 1, Scene(4, 30.0), PredictionReason.OUT_OF_VOCAB),
        ("Shift left", 0, Scene(4, 30.0), PredictionReason.NO_SUCH_LANE),
        (
            "Shift left",
            1,
            Scene(4, 30.0, (NeighborState(0, -5.0),)),
            PredictionReason.TARGET_LANE_OCCUPIED,
        ),
        ("", 1, Scene(4, 30.0), PredictionReason.EMPTY),
    ],
)
def test_language_release_rejects_commands_before_forward(
    language_release, episode, monkeypatch, instruction, lane, scene, reason
):
    predictor = Predictor(language_release)
    history = recorded_history(episode)

    def unexpected_forward(*args):
        pytest.fail("A rejected instruction must skip inference")

    monkeypatch.setattr(predictor.model, "forward", unexpected_forward)
    result = predictor.predict(
        history,
        instruction,
        history["t"][-1],
        ego_lane_index=lane,
        scene=scene,
        return_command=True,
    )
    assert not result.accepted and result.reason is reason
    assert result.waypoints is None
    assert result.fallback_command == result.command == ControlCommand(-2.0, 0.0)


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
    assert result.command is result.fallback_command is result.env_action is None
    np.testing.assert_array_equal(result.waypoints, expected)
    batch, _, _ = predictor.prepare_batch(history, timestamp)
    for key, values in batch.items():
        torch.testing.assert_close(values, inputs[key], rtol=0, atol=0)
    np.testing.assert_array_equal(
        Predictor(release).predict(history, now=timestamp).waypoints, result.waypoints
    )
    controlled = predictor.predict(history, now=timestamp, return_command=True)
    controller = PurePursuitController.from_config(
        load_controller_config(_CONFIGS / "controller.yaml")
    )
    assert controlled.accepted
    assert controlled.command == controller.step(expected, float(history["ego"][-1, 3]))
    assert controlled.fallback_command is None
    np.testing.assert_array_equal(controlled.env_action, to_env_action(*controlled.command))
    np.testing.assert_array_equal(controlled.waypoints, expected)
    repeated = predictor.predict(history, now=timestamp, return_command=True)
    assert repeated.command == controller.step(expected, float(history["ego"][-1, 3]))
    predictor.predict(history, now=timestamp + 1.0)
    restarted = predictor.predict(history, now=timestamp, return_command=True)
    assert restarted.command == controlled.command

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
        ({"now": 10.0}, PredictionReason.STALE_OBSERVATION),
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
    assert result.fallback_command == ControlCommand(-2.0, 0.0)
    assert result.command is result.env_action is None
    assert result.detail
    assert result.latency_ms >= 0
    with pytest.raises(PredictionInputError) as exc:
        predictor.prepare_batch(history, now)
    assert exc.value.reason == reason
    if reason in (PredictionReason.STALE_OBSERVATION, PredictionReason.FUTURE_TIMESTAMP):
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
    assert (
        predictor.predict(history, now=timestamp + 0.251).reason
        == PredictionReason.STALE_OBSERVATION
    )


def test_stale_stopped_observation_skips_model_and_returns_fallback(packaged, episode, monkeypatch):
    _, release, _ = packaged
    predictor = Predictor(release)
    history = recorded_history(episode)
    history["ego"][-1, 3] = 0.0
    timestamp = history["t"][-1]

    def unexpected_forward(*args):
        pytest.fail("Stale observations must skip the model")

    monkeypatch.setattr(predictor.model, "forward", unexpected_forward)
    result = predictor.predict(history, now=timestamp + 0.301, return_command=True)
    assert not result.accepted
    assert result.reason == PredictionReason.STALE_OBSERVATION
    assert result.waypoints is None
    assert result.fallback_command == result.command == ControlCommand(0.0, 0.0)
    np.testing.assert_array_equal(result.env_action, [0.0, 0.0])


def test_nan_weights_return_fallback(packaged, episode):
    _, release, _ = packaged
    predictor = Predictor(release)
    with torch.no_grad():
        for parameter in predictor.model.parameters():
            parameter.fill_(torch.nan)
    history = recorded_history(episode)
    result = predictor.predict(history, now=history["t"][-1])
    assert not result.accepted
    assert result.reason == PredictionReason.NAN_OR_INF
    assert result.waypoints is None
    assert result.fallback_command == ControlCommand(-2.0, 0.0)


def test_nan_output_from_forward_hook_is_rejected(packaged, episode):
    _, release, _ = packaged
    predictor = Predictor(release)
    history = recorded_history(episode)
    with predictor.model.register_forward_hook(
        lambda module, inputs, output: torch.full_like(output, torch.nan)
    ):
        result = predictor.predict(history, now=history["t"][-1], return_command=True)

    assert not result.accepted
    assert result.reason == PredictionReason.NAN_OR_INF
    assert result.waypoints is None
    assert result.command == result.fallback_command == ControlCommand(-2.0, 0.0)


@pytest.mark.parametrize("packaged", ["transformer"], indirect=True)
def test_extreme_finite_velocities_cannot_return_nonfinite_waypoints(packaged, episode):
    _, release, _ = packaged
    predictor = Predictor(release)
    history = recorded_history(episode)
    history["ego"][-1, 4:6] = [1e29, -1e29]
    timestamp = history["t"][-1]
    batch, _, _ = predictor.prepare_batch(history, timestamp)
    assert torch.isfinite(batch["ego_hist"]).all()
    with torch.inference_mode():
        assert not torch.isfinite(predictor.model(batch)).all()

    result = predictor.predict(history, now=timestamp)
    assert not result.accepted
    assert result.reason == PredictionReason.NAN_OR_INF
    assert result.waypoints is None
    assert result.fallback_command == ControlCommand(-2.0, 0.0)


@pytest.mark.parametrize(
    ("first_waypoint", "reason"),
    [
        ((-1.0, 0.0), PredictionReason.BACKWARDS),
        ((1.0, 4.0), PredictionReason.INFEASIBLE_LATERAL_JUMP),
        ((10.0, 0.0), PredictionReason.INFEASIBLE_SPEED),
        ((0.0, 0.0), PredictionReason.INFEASIBLE_ACCEL),
    ],
)
def test_infeasible_waypoints_return_fallback(
    packaged, episode, monkeypatch, first_waypoint, reason
):
    _, release, _ = packaged
    predictor = Predictor(release)
    history = recorded_history(episode)
    waypoints = np.zeros((10, 2), dtype=np.float32)
    waypoints[0] = first_waypoint
    normalizer = predictor.normalizer
    normalized = torch.from_numpy(
        ((waypoints - normalizer.target_mean) / normalizer.target_std).astype(np.float32)
    )
    monkeypatch.setattr(predictor.model, "forward", lambda batch: normalized.unsqueeze(0))
    result = predictor.predict(history, now=history["t"][-1], return_command=True)
    assert not result.accepted
    assert result.reason == reason
    assert result.waypoints is None
    assert result.command == result.fallback_command == ControlCommand(-2.0, 0.0)
    np.testing.assert_array_equal(result.env_action, np.array([-0.4, 0.0], dtype=np.float32))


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
    control_path = release / "controller.yaml"
    assert manifest["files"]["controller.yaml"] == compute_file_sha256(control_path)
    control = load_config(control_path)
    original = load_controller_config(_CONFIGS / "controller.yaml")
    assert "extends" not in control
    assert control["controller"] == original["controller"]
    assert control["safety"] == original["safety"]
    assert control["env"]["config"]["action"] == original["env"]["config"]["action"]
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
    sidecar.write_text(json.dumps(_TOKENIZER) + "\n", encoding="utf-8")
    new_manifest = export_release(moved, tmp_path / "release")
    copy = new_manifest.with_name("tokenizer.json")
    assert copy.read_bytes() == sidecar.read_bytes()
    assert json.loads(new_manifest.read_text())["has_tokenizer"]
    copy.write_text("{}")
    with pytest.raises(ValueError, match="SHA-256.*tokenizer"):
        Predictor(new_manifest.parent)
    copy.write_bytes(sidecar.read_bytes())
    new_manifest.with_name("controller.yaml").write_text("safety: {}\n")
    with pytest.raises(ValueError, match="SHA-256.*controller"):
        Predictor(new_manifest.parent)


@pytest.mark.parametrize("packaged", ["mlp"], indirect=True)
@pytest.mark.parametrize("embedded", [False, True], ids=["sidecar", "embedded"])
@pytest.mark.parametrize(
    ("tokenizer", "field"),
    [
        ({"version": "word-v1"}, "max_length"),
        ({**_TOKENIZER, "version": "unknown"}, "version"),
        ({**_TOKENIZER, "max_length": True}, "max_length"),
        ({**_TOKENIZER, "vocab": {"[PAD]": 0, "[UNK]": 1, "keep": 1}}, "vocab"),
    ],
)
def test_export_rejects_invalid_tokenizer(packaged, tmp_path, embedded, tokenizer, field):
    checkpoint, _, _ = packaged
    moved = tmp_path / "best.pt"
    if embedded:
        payload = torch.load(checkpoint, weights_only=True)
        torch.save({**payload, "tokenizer": tokenizer}, moved)
    else:
        moved.write_bytes(checkpoint.read_bytes())
        moved.with_name("tokenizer.json").write_text(json.dumps(tokenizer), encoding="utf-8")

    release = tmp_path / "release"
    with pytest.raises(ValueError, match=field):
        export_release(moved, release)
    assert not release.exists()


def test_untraceable_export_keeps_eager_release(packaged, tmp_path, monkeypatch):
    checkpoint, _, _ = packaged
    out = tmp_path / "release"
    out.mkdir()

    def fail_trace(*args, **kwargs):
        raise torch.jit.TracingCheckError("simulated trace mismatch", None)

    monkeypatch.setattr("hwil.export.torch.jit.trace", fail_trace)
    export_release(checkpoint, out)
    predictor = Predictor(out)
    assert predictor.manifest["torchscript"] == "unavailable"
    assert not (out / "model.torchscript.pt").exists()


def test_export_refuses_to_overwrite_an_existing_release(packaged):
    checkpoint, release, _ = packaged
    original = {path.name: path.read_bytes() for path in release.iterdir()}

    with pytest.raises(FileExistsError, match="new or empty directory"):
        export_release(checkpoint, release)

    assert {path.name: path.read_bytes() for path in release.iterdir()} == original
    Predictor(release)


def test_interrupted_publish_leaves_no_partial_release(packaged, tmp_path, monkeypatch):
    checkpoint, _, _ = packaged
    out = tmp_path / "interrupted"

    def fail_publish(staging, target):
        assert target == out
        assert not target.exists()
        Predictor(staging)
        raise OSError("simulated publish failure")

    monkeypatch.setattr(Path, "rename", fail_publish)
    with pytest.raises(OSError, match="simulated publish failure"):
        export_release(checkpoint, out)

    assert not out.exists()
    assert not list(tmp_path.iterdir())


def test_loads_existing_v1_release_with_safety_defaults(packaged, episode, tmp_path):
    _, release, _ = packaged
    legacy = copytree(release, tmp_path / "legacy")
    control = legacy / "controller.yaml"
    control.unlink()
    config_path = legacy / "config.yaml"
    config = load_config(config_path)
    config["inference"]["max_age_s"] = 0.5
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    manifest_path = legacy / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    del manifest["files"][control.name]
    manifest["files"][config_path.name] = compute_file_sha256(config_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    predictor = Predictor(legacy)
    history = recorded_history(episode)
    timestamp = history["t"][-1]
    assert predictor.predict(history, now=timestamp + 0.4, return_command=True).accepted
    rejected = predictor.predict(history, now=timestamp + 0.6)
    assert rejected.reason == PredictionReason.STALE_OBSERVATION
    assert rejected.fallback_command == ControlCommand(-2.0, 0.0)


def _check_quantized_predictor(checkpoint, release, history):
    torch.set_num_threads(1)
    export_release(checkpoint, release, quantize=True)
    predictor = Predictor(release)
    assert predictor.manifest["quantization"] == "dynamic-qint8"
    assert any(
        isinstance(layer, torch.ao.nn.quantized.dynamic.Linear)
        for layer in predictor.model.modules()
    )
    result = predictor.predict(history, now=history["t"][-1])
    assert result.accepted and result.waypoints.shape == (10, 2)
    assert np.isfinite(result.waypoints).all()
    again = Predictor(release).predict(history, now=history["t"][-1])
    np.testing.assert_array_equal(result.waypoints, again.waypoints)

    manifest_path = release / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    active_engine = torch.backends.quantized.engine
    required_engine = "onednn" if active_engine == "x86" else "x86"
    manifest["quantized_engine"] = required_engine
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    expected = f"qint8.*{required_engine!r}.*{active_engine!r}.*fp32.*re-export"
    with pytest.raises(ValueError, match=expected):
        Predictor(release)


def test_quantized_predictor_loads_and_runs(packaged, episode, tmp_path):
    checkpoint, _, _ = packaged
    child = get_context("spawn").Process(
        target=_check_quantized_predictor,
        args=(checkpoint, tmp_path / "quantized", recorded_history(episode)),
    )
    child.start()
    child.join(timeout=60)
    if child.is_alive():
        child.kill()
        child.join()
        child.close()
        pytest.fail("Quantized predictor subprocess timed out after 60 seconds")

    exit_code = child.exitcode
    child.close()
    # Windows can report STATUS_ILLEGAL_INSTRUCTION as a signed or unsigned exit code.
    if exit_code == -signal.SIGILL or (exit_code & 0xFFFFFFFF) == 0xC000001D:
        pytest.skip("Quantized predictor hit an illegal instruction on this runner's CPU")
    assert exit_code == 0, f"Quantized predictor subprocess exited with code {exit_code}"
