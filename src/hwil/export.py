"""Package CPU waypoint policies and their inference configuration."""

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import torch
import yaml
from torch import nn

from hwil.config import Config, load_config
from hwil.dataset import (
    EGO_FEATURE_DIM,
    NBR_FEATURE_DIM,
    Normalizer,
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
            traced.save(str(path))
    except (RuntimeError, TypeError) as exc:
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
