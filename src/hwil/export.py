"""Package and run CPU waypoint policies with the training input contract."""

import json
import logging
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns, time
from typing import Any

import numpy as np
import torch
import yaml
from numpy.typing import NDArray
from torch import nn

from hwil.config import Config, load_config
from hwil.controller import (
    ControlCommand,
    PurePursuitController,
    load_controller_config,
    to_env_action,
)
from hwil.dataset import (
    EGO_FEATURE_DIM,
    EGO_SPEED_INDEX,
    NBR_FEATURE_DIM,
    Normalizer,
    build_window,
    compute_file_sha256,
)
from hwil.language import EgoState, InstructionValidator, Scene, ValidatorConfig, WordTokenizer
from hwil.language import Reason as InstructionReason
from hwil.models import build_model
from hwil.safety import SafetyConfig, SafetyLayer, SafetyReason
from hwil.train import load_checkpoint

CONTRACT_VERSION = "hwil-waypoints-v1"
DEFAULT_MAX_AGE_S = SafetyConfig().max_obs_age_s
DEFAULT_DT_TOLERANCE_S = 0.001
DEFAULT_CONTROLLER_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "controller.yaml"
LOGGER = logging.getLogger(__name__)
_REQUIRED_FILES = {"model.pt", "config.yaml", "normalizer.json", "tokenizer.json"}
_CONTROLLER_FILE = "controller.yaml"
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


def _validate_tokenizer(payload: object) -> None:
    """Check the Phase 7 WordTokenizer schema before packaging its data."""
    if not isinstance(payload, dict):
        raise ValueError("Tokenizer must be a JSON object")
    if payload.get("version") != "word-v1":
        raise ValueError(f"Unsupported tokenizer version: {payload.get('version')!r}")
    max_length = payload.get("max_length")
    if type(max_length) is not int or max_length < 1:
        raise ValueError("Tokenizer max_length must be a positive integer")
    vocab = payload.get("vocab")
    if not isinstance(vocab, dict) or any(
        not isinstance(token, str) or type(token_id) is not int for token, token_id in vocab.items()
    ):
        raise ValueError("Tokenizer vocab must map strings to integer IDs")
    if (
        vocab.get("[PAD]") != 0
        or vocab.get("[UNK]") != 1
        or set(vocab.values()) != set(range(len(vocab)))
    ):
        raise ValueError("Tokenizer vocab must use consecutive IDs with [PAD]=0 and [UNK]=1")


def _write_tokenizer(checkpoint_path: Path, checkpoint: Config, destination: Path) -> bool:
    tokenizer = checkpoint.get("tokenizer")
    if tokenizer is not None:
        _validate_tokenizer(tokenizer)
        destination.write_text(json.dumps(tokenizer, indent=2) + "\n", encoding="utf-8")
        return True
    sidecar = checkpoint_path.with_name("tokenizer.json")
    if sidecar.is_file():
        contents = sidecar.read_bytes()
        try:
            tokenizer = json.loads(contents.decode("utf-8"))
        except ValueError as error:
            raise ValueError(f"Invalid tokenizer JSON in {sidecar}") from error
        _validate_tokenizer(tokenizer)
        destination.write_bytes(contents)
        return True
    destination.write_text('{"available": false}\n', encoding="utf-8")
    return False


def export_release(
    checkpoint: str | Path,
    out_dir: str | Path,
    *,
    quantize: bool = False,
    controller_config: str | Path = DEFAULT_CONTROLLER_CONFIG,
) -> Path:
    """Publish a CPU policy in a new or empty directory and return its manifest path."""
    output = Path(out_dir)
    if output.is_symlink() or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
        raise FileExistsError(f"Release output must be a new or empty directory: {output}")

    checkpoint_path = Path(checkpoint)
    model, payload = load_checkpoint(checkpoint_path)
    config = {
        **payload["run_config"],
        **payload["model_config"],
        "inference": {"dt_tolerance_s": DEFAULT_DT_TOLERANCE_S},
    }
    control = load_controller_config(controller_config)
    control_settings = {
        "controller": control["controller"],
        "safety": control["safety"],
        "env": {"config": {"action": control["env"]["config"]["action"]}},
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

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".hwil-release-") as temp_dir:
        staging = Path(temp_dir) / "release"
        staging.mkdir()
        torch.save(model.state_dict(), staging / "model.pt")
        (staging / "config.yaml").write_text(
            yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
        )
        (staging / _CONTROLLER_FILE).write_text(
            yaml.safe_dump(control_settings, sort_keys=False), encoding="utf-8"
        )
        normalizer.save(staging / "normalizer.json")
        has_tokenizer = _write_tokenizer(checkpoint_path, payload, staging / "tokenizer.json")
        # A trace would freeze the language model's data-dependent prefix length.
        torchscript = (
            "unavailable"
            if config["model"].get("language")
            else _trace_policy(model, config, staging / _SCRIPT_FILE)
        )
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

        # Windows cannot rename onto an empty directory. rmdir also protects any
        # populated directory published by another process while we were staging.
        with suppress(FileNotFoundError):
            output.rmdir()
        staging.rename(output)
    return output / "manifest.json"


def _load_release(directory: Path) -> tuple[nn.Module, Config, Normalizer, Config, Config]:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["io_contract_version"] != CONTRACT_VERSION:
        raise ValueError(f"Unsupported I/O contract: {manifest['io_contract_version']!r}")
    expected = _REQUIRED_FILES.copy()
    if _CONTROLLER_FILE in manifest["files"]:
        expected.add(_CONTROLLER_FILE)
    if manifest["torchscript"] == "traced":
        expected.add(_SCRIPT_FILE)
    if manifest["files"].keys() != expected:
        raise ValueError("Release manifest does not list the expected files")
    for filename, digest in manifest["files"].items():
        path = directory / filename
        if not path.is_file() or compute_file_sha256(path) != digest:
            raise ValueError(f"Release SHA-256 mismatch or missing file: {filename}")

    config = load_config(directory / "config.yaml")
    if _CONTROLLER_FILE in expected:
        control_settings = load_config(directory / _CONTROLLER_FILE)
    else:
        # Older v1 releases bundled only the input-age limit and model configuration.
        control_settings = {
            "controller": {},
            "safety": {"max_obs_age_s": config["inference"]["max_age_s"]},
            "env": {"config": {"action": {}}},
        }
    normalizer = Normalizer.load(directory / "normalizer.json")
    if (normalizer.data_version, normalizer.split_file_sha256) != (
        manifest["data_version"],
        manifest["split_file_sha256"],
    ):
        raise ValueError("Release normalizer provenance does not match the manifest")
    model = build_model(config).eval()
    if manifest["quantization"] == "dynamic-qint8":
        active_engine = torch.backends.quantized.engine
        required_engine = manifest["quantized_engine"]
        if active_engine != required_engine:
            raise ValueError(
                f"This qint8 release requires quantization backend {required_engine!r}, "
                f"but PyTorch is using {active_engine!r}. Use the fp32 release or re-export "
                "with --quantize from the original fp32 checkpoint on the target backend."
            )
        model = _dynamic_quantize(model)
    elif manifest["quantization"] is not None:
        raise ValueError(f"Unsupported quantization: {manifest['quantization']!r}")
    model.load_state_dict(torch.load(directory / "model.pt", map_location="cpu", weights_only=True))
    return model, config, normalizer, manifest, control_settings


class PredictionReason(StrEnum):
    OK = SafetyReason.OK
    WRONG_HISTORY_LENGTH = "WRONG_HISTORY_LENGTH"
    BAD_SHAPE = SafetyReason.BAD_SHAPE
    BAD_DTYPE = "BAD_DTYPE"
    NON_FINITE = "NON_FINITE"
    NON_MONOTONIC_TIMESTAMPS = "NON_MONOTONIC_TIMESTAMPS"
    BAD_TIMESTEP = "BAD_TIMESTEP"
    INVALID_CLOCK = "INVALID_CLOCK"
    FUTURE_TIMESTAMP = "FUTURE_TIMESTAMP"
    NAN_OR_INF = SafetyReason.NAN_OR_INF
    INFEASIBLE_SPEED = SafetyReason.INFEASIBLE_SPEED
    INFEASIBLE_ACCEL = SafetyReason.INFEASIBLE_ACCEL
    INFEASIBLE_LATERAL_JUMP = SafetyReason.INFEASIBLE_LATERAL_JUMP
    BACKWARDS = SafetyReason.BACKWARDS
    STALE_OBSERVATION = SafetyReason.STALE_OBSERVATION
    EMPTY = InstructionReason.EMPTY
    OUT_OF_VOCAB = InstructionReason.OUT_OF_VOCAB
    LOW_CONFIDENCE = InstructionReason.LOW_CONFIDENCE
    INVALID_SCENE = InstructionReason.INVALID_SCENE
    NO_SUCH_LANE = InstructionReason.NO_SUCH_LANE
    TARGET_LANE_OCCUPIED = InstructionReason.TARGET_LANE_OCCUPIED
    AT_SPEED_LIMIT = InstructionReason.AT_SPEED_LIMIT
    BELOW_MIN_SPEED = InstructionReason.BELOW_MIN_SPEED


class PredictionInputError(ValueError):
    """An invalid history or instruction supplied to inference."""

    def __init__(
        self,
        reason: PredictionReason,
        detail: str,
        timestamp: float | None = None,
        observation_age_s: float | None = None,
        *,
        ego_speed: float | None = None,
    ) -> None:
        super().__init__(detail)
        self.reason = reason
        self.timestamp = timestamp
        self.observation_age_s = observation_age_s
        self.ego_speed = ego_speed


@dataclass(frozen=True)
class Prediction:
    waypoints: NDArray[np.float32] | None
    timestamp: float | None
    observation_age_s: float | None
    latency_ms: float
    accepted: bool
    reason: PredictionReason
    detail: str | None = None
    fallback_command: ControlCommand | None = None
    command: ControlCommand | None = None
    env_action: NDArray[np.float32] | None = None


class Predictor:
    """Load a packaged CPU policy and predict waypoints from raw world-frame observations."""

    def __init__(
        self,
        release_dir: str | Path,
        *,
        max_age_s: float | None = None,
        dt_tolerance_s: float | None = None,
    ) -> None:
        directory = Path(release_dir)
        self.model, self.config, self.normalizer, self.manifest, control = _load_release(directory)
        self.tokenizer: WordTokenizer | None = None
        self._instruction_validator: InstructionValidator | None = None
        model_settings = self.config["model"]
        if model_settings.get("language"):
            if not self.manifest["has_tokenizer"]:
                raise ValueError("A language release must include a tokenizer")
            self.tokenizer = WordTokenizer.load(directory / "tokenizer.json")
            if (self.tokenizer.vocab_size, self.tokenizer.max_length) != (
                model_settings["instruction_vocab_size"],
                model_settings["instruction_max_length"],
            ):
                raise ValueError("Release tokenizer does not match the model dimensions")
            annotations = self.config.get("language", {}).get("annotations", {})
            validator_config = ValidatorConfig(**annotations.get("validator", {}))
            self._instruction_validator = InstructionValidator(self.tokenizer, validator_config)
        sequence = self.config["sequence"]
        self.history_frames = int(sequence["history_frames"])
        self.prediction_steps = int(sequence["prediction_steps"])
        self.dt = float(sequence["dt"])
        self.max_neighbors = int(self.config["data"]["neighbors"])
        settings = self.config["inference"]
        self.max_age_s = (
            control["safety"].get("max_obs_age_s", DEFAULT_MAX_AGE_S)
            if max_age_s is None
            else max_age_s
        )
        self.dt_tolerance_s = (
            settings["dt_tolerance_s"] if dt_tolerance_s is None else dt_tolerance_s
        )
        if not isfinite(self.max_age_s) or self.max_age_s < 0:
            raise ValueError("max_age_s must be finite and non-negative")
        if not (isfinite(self.dt) and 0 <= self.dt_tolerance_s < self.dt):
            raise ValueError("dt_tolerance_s must be non-negative and smaller than dt")
        control["sequence"] = sequence
        control["safety"]["max_obs_age_s"] = self.max_age_s
        self.safety = SafetyLayer.from_config(control)
        self.controller = PurePursuitController.from_config(control)
        self._action_config = control["env"]["config"]["action"]

    def reset_controller(self) -> None:
        """Clear the controller's PID and rate limits between observation streams."""
        self.controller.reset()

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
        batch, timestamp, age, _ = self._prepare_batch(history, now)
        self._encode_instruction(batch, None)
        return batch, timestamp, age

    def _encode_instruction(self, batch: dict[str, torch.Tensor], instruction: str | None) -> None:
        if self.tokenizer is not None:
            tokens, mask = self.tokenizer.encode(instruction or "")
            batch["instr_tokens"] = torch.from_numpy(tokens).unsqueeze(0)
            batch["instr_mask"] = torch.from_numpy(mask).unsqueeze(0)

    def _prepare_batch(
        self, history: History, now: float
    ) -> tuple[dict[str, torch.Tensor], float, float, float]:
        if (
            isinstance(now, bool)
            or not isinstance(now, (float, int, np.floating, np.integer))
            or not isfinite(now)
        ):
            raise PredictionInputError(PredictionReason.INVALID_CLOCK, "now must be finite seconds")
        arrays = self._history_arrays(history)
        speed = float(arrays["ego"][-1, EGO_SPEED_INDEX])
        times = arrays["t"].astype(np.float64, copy=False)
        if np.any(times[1:] <= times[:-1]):
            raise PredictionInputError(
                PredictionReason.NON_MONOTONIC_TIMESTAMPS,
                "t must strictly increase",
                ego_speed=speed,
            )
        if np.any(np.abs(np.diff(times) - self.dt) > self.dt_tolerance_s):
            raise PredictionInputError(
                PredictionReason.BAD_TIMESTEP,
                f"Expected intervals of {self.dt} ± {self.dt_tolerance_s} seconds",
                ego_speed=speed,
            )
        timestamp = float(times[-1])
        age = float(now - timestamp)
        if age < 0:
            raise PredictionInputError(
                PredictionReason.FUTURE_TIMESTAMP,
                "now precedes the last observation timestamp",
                timestamp,
                age,
                ego_speed=speed,
            )
        if age > self.max_age_s:
            raise PredictionInputError(
                PredictionReason.STALE_OBSERVATION,
                f"Observation age {age:.6f} s exceeds {self.max_age_s} s",
                timestamp,
                age,
                ego_speed=speed,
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
                PredictionReason.NON_FINITE,
                "Normalized input contains NaN or inf",
                timestamp,
                age,
                ego_speed=speed,
            )
        batch = {key: torch.from_numpy(normalized[key]).unsqueeze(0) for key in _MODEL_INPUTS}
        return batch, timestamp, age, speed

    @torch.inference_mode()
    def predict(
        self,
        history: History,
        instruction: str | None = None,
        now: float | None = None,
        *,
        return_command: bool = False,
        ego_lane_index: int | None = None,
        scene: Scene | None = None,
    ) -> Prediction:
        """Validate an optional language command and return feasible ego-frame waypoints."""
        started = perf_counter_ns()
        now = time() if now is None else now
        waypoints = None
        command = None
        fallback = None
        detail = None
        try:
            batch, timestamp, age, speed = self._prepare_batch(history, now)
            if self._instruction_validator is not None and instruction is not None:
                if not isinstance(instruction, str):
                    raise PredictionInputError(
                        PredictionReason.BAD_DTYPE,
                        "instruction must be a string",
                        timestamp,
                        age,
                        ego_speed=speed,
                    )
                if (
                    not isinstance(scene, Scene)
                    or not isinstance(ego_lane_index, (int, np.integer))
                    or isinstance(ego_lane_index, bool)
                ):
                    raise PredictionInputError(
                        PredictionReason.INVALID_SCENE,
                        "A language instruction requires ego_lane_index and a Scene",
                        timestamp,
                        age,
                        ego_speed=speed,
                    )
                instruction_decision = self._instruction_validator.check(
                    instruction, EgoState(ego_lane_index, speed), scene
                )
                if not instruction_decision.accepted:
                    raise PredictionInputError(
                        PredictionReason(instruction_decision.reason),
                        "InstructionValidator rejected the instruction",
                        timestamp,
                        age,
                        ego_speed=speed,
                    )
        except PredictionInputError as exc:
            timestamp, age = exc.timestamp, exc.observation_age_s
            reason, detail = exc.reason, str(exc)
            fallback = self.safety.fallback_for_speed(exc.ego_speed)
        else:
            self._encode_instruction(batch, instruction)
            normalized = self.model(batch)
            if normalized.shape == (1, self.prediction_steps, 2):
                waypoints = self.normalizer.denormalize_target(normalized[0]).numpy()
            else:
                waypoints = np.empty((0, 2), dtype=np.float32)
            decision = self.safety.check(waypoints, timestamp, now, speed)
            reason = PredictionReason(decision.reason)
            if decision.accepted:
                if return_command:
                    command = self.controller.step(waypoints, speed)
            else:
                fallback = decision.fallback
        if fallback is not None:
            self.reset_controller()
            waypoints = None
            if return_command:
                command = fallback
        env_action = to_env_action(*command, self._action_config) if command is not None else None
        return Prediction(
            waypoints,
            timestamp,
            age,
            (perf_counter_ns() - started) / 1e6,
            fallback is None,
            reason,
            detail,
            fallback,
            command,
            env_action,
        )
