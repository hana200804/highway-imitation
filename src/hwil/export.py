"""Package and run CPU waypoint policies with the training input contract."""

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from math import isfinite
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import perf_counter_ns, time
from typing import Any

import numpy as np
import torch
import yaml
from numpy.typing import NDArray
from torch import nn

from hwil.config import Config, load_config
from hwil.dataset import (
    EGO_FEATURE_DIM,
    NBR_FEATURE_DIM,
    Normalizer,
    build_window,
    compute_file_sha256,
)
from hwil.models import build_model
from hwil.train import load_checkpoint

CONTRACT_VERSION = "hwil-waypoints-v1"
DEFAULT_MAX_AGE_S = 0.5
DEFAULT_DT_TOLERANCE_S = 0.001
LOGGER = logging.getLogger(__name__)
_REQUIRED_FILES = {"model.pt", "config.yaml", "normalizer.json", "tokenizer.json"}
_SCRIPT_FILE = "model.torchscript.pt"
_FRAME_FIELDS = ("t", "ego", "neighbors", "neighbor_mask")
_MODEL_INPUTS = ("ego_hist", "nbr_hist", "nbr_mask")
type History = Mapping[str, Any] | Sequence[Mapping[str, Any]] | np.ndarray


def _dynamic_quantize(model: nn.Module) -> nn.Module:
    # The Transformer encoder fast path expects ordinary floating-point weights.
    names = {
        name
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and not name.startswith("encoder.")
    }
    return torch.ao.quantization.quantize_dynamic(model, names, dtype=torch.qint8)


def _trace_policy(model: nn.Module, config: Config, path: Path) -> str:
    history = config["sequence"]["history_frames"]
    neighbors = config["data"]["neighbors"]
    generator = torch.Generator().manual_seed(0)
    ego_hist = torch.randn(1, history, EGO_FEATURE_DIM, generator=generator)
    nbr_hist = torch.randn(1, history, neighbors, NBR_FEATURE_DIM, generator=generator)
    shape = (1, history, neighbors)
    batch = {
        "ego_hist": ego_hist,
        "nbr_hist": nbr_hist,
        "nbr_mask": torch.ones(shape, dtype=torch.bool),
    }
    padded = {**batch, "nbr_mask": torch.rand(shape, generator=generator) > 0.5}
    empty = {**batch, "nbr_mask": torch.zeros(shape, dtype=torch.bool)}
    try:
        with torch.inference_mode():
            traced = torch.jit.trace(model, (batch,), check_inputs=[(padded,), (empty,)])
            for sample in (batch, padded, empty):
                torch.testing.assert_close(traced(sample), model(sample))
            traced.save(str(path))
    except (torch.jit.TracingCheckError, AssertionError, RuntimeError, TypeError) as exc:
        LOGGER.warning("TorchScript trace unavailable: %s", exc)
        path.unlink(missing_ok=True)
        return "unavailable"
    return "traced"


def _write_tokenizer(checkpoint_path: Path, checkpoint: Config, destination: Path) -> bool:
    if checkpoint.get("tokenizer") is not None:
        destination.write_text(
            json.dumps(checkpoint["tokenizer"], indent=2) + "\n", encoding="utf-8"
        )
        return True
    sidecar = checkpoint_path.with_name("tokenizer.json")
    if sidecar.is_file():
        copyfile(sidecar, destination)
        return True
    destination.write_text('{"available": false}\n', encoding="utf-8")
    return False


def export_release(
    checkpoint: str | Path,
    out_dir: str | Path,
    *,
    quantize: bool = False,
) -> Path:
    """Export a Phase 4 checkpoint to a CPU release and return its manifest path."""
    checkpoint_path = Path(checkpoint)
    model, payload = load_checkpoint(checkpoint_path)
    config = {
        **payload["run_config"],
        **payload["model_config"],
        "inference": {"max_age_s": DEFAULT_MAX_AGE_S, "dt_tolerance_s": DEFAULT_DT_TOLERANCE_S},
    }
    normalizer = Normalizer.from_dict(payload["normalization_stats"])
    provenance = (payload["data_version"], payload["split_file_sha256"])
    if provenance != (normalizer.data_version, normalizer.split_file_sha256):
        raise ValueError("Checkpoint data provenance does not match its saved normalizer")
    if provenance[0] != config["data"]["version"]:
        raise ValueError("Checkpoint data version does not match its run config")

    model_class = type(model).__name__
    num_parameters = sum(parameter.numel() for parameter in model.parameters())
    if quantize:
        model = _dynamic_quantize(model)

    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp_dir:
        staging = Path(temp_dir)
        torch.save(model.state_dict(), staging / "model.pt")
        (staging / "config.yaml").write_text(
            yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
        )
        normalizer.save(staging / "normalizer.json")
        has_tokenizer = _write_tokenizer(checkpoint_path, payload, staging / "tokenizer.json")
        torchscript = _trace_policy(model, config, staging / _SCRIPT_FILE)
        hashes = {path.name: compute_file_sha256(path) for path in sorted(staging.iterdir())}
        manifest = {
            "io_contract_version": CONTRACT_VERSION,
            "model_type": config["model"]["type"],
            "model_class": model_class,
            "num_parameters": num_parameters,
            "data_version": provenance[0],
            "split_file_sha256": provenance[1],
            "git_commit": payload["git"]["commit"],
            "created_at": datetime.now(UTC).isoformat(),
            "torch_version": str(torch.__version__),
            "torchscript": torchscript,
            "quantization": "dynamic-qint8" if quantize else None,
            "quantized_engine": torch.backends.quantized.engine if quantize else None,
            "has_tokenizer": has_tokenizer,
            "files": hashes,
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )

        for name in hashes:
            (staging / name).replace(output / name)
        if torchscript == "unavailable":
            (output / _SCRIPT_FILE).unlink(missing_ok=True)
        return (staging / "manifest.json").replace(output / "manifest.json")


def _load_release(directory: Path) -> tuple[nn.Module, Config, Normalizer, Config]:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["io_contract_version"] != CONTRACT_VERSION:
        raise ValueError(f"Unsupported I/O contract: {manifest['io_contract_version']!r}")
    expected = _REQUIRED_FILES.copy()
    if manifest["torchscript"] == "traced":
        expected.add(_SCRIPT_FILE)
    if manifest["files"].keys() != expected:
        raise ValueError("Release manifest does not list the expected files")
    for filename, digest in manifest["files"].items():
        path = directory / filename
        if not path.is_file() or compute_file_sha256(path) != digest:
            raise ValueError(f"Release SHA-256 mismatch or missing file: {filename}")

    config = load_config(directory / "config.yaml")
    normalizer = Normalizer.load(directory / "normalizer.json")
    if (normalizer.data_version, normalizer.split_file_sha256) != (
        manifest["data_version"],
        manifest["split_file_sha256"],
    ):
        raise ValueError("Release normalizer provenance does not match the manifest")
    model = build_model(config).eval()
    if manifest["quantization"] == "dynamic-qint8":
        if torch.backends.quantized.engine != manifest["quantized_engine"]:
            raise ValueError(
                f"Release requires torch.backends.quantized.engine={manifest['quantized_engine']!r}"
            )
        model = _dynamic_quantize(model)
    elif manifest["quantization"] is not None:
        raise ValueError(f"Unsupported quantization: {manifest['quantization']!r}")
    model.load_state_dict(torch.load(directory / "model.pt", map_location="cpu", weights_only=True))
    return model, config, normalizer, manifest


class PredictionReason(StrEnum):
    OK = "OK"
    WRONG_HISTORY_LENGTH = "WRONG_HISTORY_LENGTH"
    BAD_SHAPE = "BAD_SHAPE"
    BAD_DTYPE = "BAD_DTYPE"
    NON_FINITE = "NON_FINITE"
    NON_MONOTONIC_TIMESTAMPS = "NON_MONOTONIC_TIMESTAMPS"
    BAD_TIMESTEP = "BAD_TIMESTEP"
    INVALID_CLOCK = "INVALID_CLOCK"
    FUTURE_TIMESTAMP = "FUTURE_TIMESTAMP"
    STALE_INPUT = "STALE_INPUT"


class PredictionInputError(ValueError):
    """An invalid history supplied to the inference preprocessing API."""

    def __init__(
        self,
        reason: PredictionReason,
        detail: str,
        timestamp: float | None = None,
        observation_age_s: float | None = None,
    ) -> None:
        super().__init__(detail)
        self.reason = reason
        self.timestamp = timestamp
        self.observation_age_s = observation_age_s


@dataclass(frozen=True)
class Prediction:
    waypoints: NDArray[np.float32] | None
    timestamp: float | None
    observation_age_s: float | None
    latency_ms: float
    accepted: bool
    reason: PredictionReason
    detail: str | None = None


class Predictor:
    """Load a packaged CPU policy and predict waypoints from raw world-frame observations."""

    def __init__(
        self,
        release_dir: str | Path,
        *,
        max_age_s: float | None = None,
        dt_tolerance_s: float | None = None,
    ) -> None:
        self.model, self.config, self.normalizer, self.manifest = _load_release(Path(release_dir))
        sequence = self.config["sequence"]
        self.history_frames = int(sequence["history_frames"])
        self.prediction_steps = int(sequence["prediction_steps"])
        self.dt = float(sequence["dt"])
        self.max_neighbors = int(self.config["data"]["neighbors"])
        settings = self.config["inference"]
        self.max_age_s = settings["max_age_s"] if max_age_s is None else max_age_s
        self.dt_tolerance_s = (
            settings["dt_tolerance_s"] if dt_tolerance_s is None else dt_tolerance_s
        )
        if not isfinite(self.max_age_s) or self.max_age_s < 0:
            raise ValueError("max_age_s must be finite and non-negative")
        if not (isfinite(self.dt) and 0 <= self.dt_tolerance_s < self.dt):
            raise ValueError("dt_tolerance_s must be non-negative and smaller than dt")

    def _check_length(self, length: int) -> None:
        if length != self.history_frames:
            raise PredictionInputError(
                PredictionReason.WRONG_HISTORY_LENGTH,
                f"Expected {self.history_frames} history frames, got {length}",
            )

    def _history_arrays(self, history: History) -> dict[str, np.ndarray]:
        try:
            if isinstance(history, Mapping) or (
                isinstance(history, np.ndarray) and history.dtype.names is not None
            ):
                arrays = {name: np.asarray(history[name]) for name in _FRAME_FIELDS}
            else:
                self._check_length(len(history))
                arrays = {
                    name: np.asarray([frame[name] for frame in history]) for name in _FRAME_FIELDS
                }
        except PredictionInputError:
            raise
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise PredictionInputError(
                PredictionReason.BAD_SHAPE,
                "Expected t, ego, neighbors, and neighbor_mask with consistent frame shapes",
            ) from exc

        k, m = self.history_frames, self.max_neighbors
        if arrays["t"].ndim == 1:
            self._check_length(len(arrays["t"]))
        expected = {"t": (k,), "ego": (k, 6), "neighbors": (k, m, 5), "neighbor_mask": (k, m)}
        for name, shape in expected.items():
            if arrays[name].shape != shape:
                raise PredictionInputError(
                    PredictionReason.BAD_SHAPE,
                    f"{name} must have shape {shape}, got {arrays[name].shape}",
                )
        for name in ("t", "ego", "neighbors"):
            if arrays[name].dtype.kind not in "fiu":
                raise PredictionInputError(
                    PredictionReason.BAD_DTYPE, f"{name} must be real numeric"
                )
            if not np.isfinite(arrays[name]).all():
                raise PredictionInputError(
                    PredictionReason.NON_FINITE, f"{name} contains NaN or inf"
                )
        if arrays["neighbor_mask"].dtype != np.bool_:
            raise PredictionInputError(
                PredictionReason.BAD_DTYPE, "neighbor_mask must have boolean dtype"
            )
        return arrays

    def prepare_batch(
        self, history: History, now: float | None = None
    ) -> tuple[dict[str, torch.Tensor], float, float]:
        """Validate and preprocess a batch of one, or raise PredictionInputError."""
        now = time() if now is None else now
        if (
            isinstance(now, bool)
            or not isinstance(now, (float, int, np.floating, np.integer))
            or not isfinite(now)
        ):
            raise PredictionInputError(PredictionReason.INVALID_CLOCK, "now must be finite seconds")
        arrays = self._history_arrays(history)
        times = arrays["t"].astype(np.float64, copy=False)
        if np.any(times[1:] <= times[:-1]):
            raise PredictionInputError(
                PredictionReason.NON_MONOTONIC_TIMESTAMPS, "t must strictly increase"
            )
        if np.any(np.abs(np.diff(times) - self.dt) > self.dt_tolerance_s):
            raise PredictionInputError(
                PredictionReason.BAD_TIMESTEP,
                f"Expected intervals of {self.dt} ± {self.dt_tolerance_s} seconds",
            )
        timestamp = float(times[-1])
        age = float(now - timestamp)
        if age < 0:
            raise PredictionInputError(
                PredictionReason.FUTURE_TIMESTAMP,
                "now precedes the last observation timestamp",
                timestamp,
                age,
            )
        if age > self.max_age_s:
            raise PredictionInputError(
                PredictionReason.STALE_INPUT,
                f"Observation age {age:.6f} s exceeds {self.max_age_s} s",
                timestamp,
                age,
            )

        # build_window also computes a target. These internal rows only satisfy that API.
        # Discard the dummy target before normalization and never pass it to the model.
        n = self.prediction_steps
        episode = {
            **arrays,
            "t": np.concatenate((times, timestamp + self.dt * np.arange(1, n + 1))),
            "ego": np.pad(arrays["ego"], ((0, n), (0, 0)), mode="edge"),
        }
        with np.errstate(over="ignore", invalid="ignore"):
            window = build_window(
                episode,
                self.history_frames - 1,
                history_frames=self.history_frames,
                prediction_steps=n,
                max_neighbors=self.max_neighbors,
            )
            normalized = self.normalizer.normalize_batch(
                {key: window[key] for key in _MODEL_INPUTS}
            )
        if not all(np.isfinite(normalized[key]).all() for key in ("ego_hist", "nbr_hist")):
            raise PredictionInputError(
                PredictionReason.NON_FINITE, "Normalized input contains NaN or inf", timestamp, age
            )
        batch = {key: torch.from_numpy(normalized[key]).unsqueeze(0) for key in _MODEL_INPUTS}
        return batch, timestamp, age

    @torch.inference_mode()
    def predict(
        self, history: History, instruction: str | None = None, now: float | None = None
    ) -> Prediction:
        """Predict ego-frame metres. Phase 4 policies ignore the optional instruction."""
        started = perf_counter_ns()
        try:
            batch, timestamp, age = self.prepare_batch(history, now)
        except PredictionInputError as exc:
            return Prediction(
                None,
                exc.timestamp,
                exc.observation_age_s,
                (perf_counter_ns() - started) / 1e6,
                False,
                exc.reason,
                str(exc),
            )
        normalized = self.model(batch).squeeze(0)
        waypoints = self.normalizer.denormalize_target(normalized).numpy()

        # Phase 5 hook: pass these candidates through SafetyLayer before accepting.
        return Prediction(
            waypoints,
            timestamp,
            age,
            (perf_counter_ns() - started) / 1e6,
            True,
            PredictionReason.OK,
        )
