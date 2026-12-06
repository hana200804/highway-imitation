"""Load experiment settings and record the source revision used for a run."""

import os
import subprocess
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

type Config = dict[str, Any]


def load_config(path: str | Path, overrides: Mapping[str, Any] | None = None) -> Config:
    """Read a YAML mapping and apply nested overrides."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    if overrides is not None:
        _merge_overrides(config, overrides)
    return config


def _merge_overrides(config: Config, overrides: Mapping[str, Any]) -> None:
    for key, value in overrides.items():
        if isinstance(config.get(key), dict) and isinstance(value, Mapping):
            _merge_overrides(config[key], value)
        else:
            config[key] = deepcopy(value)


def resolve_data_root() -> Path:
    """Resolve HWIL_DATA_ROOT, falling back to ./data."""
    return Path(os.environ.get("HWIL_DATA_ROOT") or "data").expanduser().resolve()


def git_provenance(repo_dir: str | Path = ".") -> Config:
    """Read the current commit and working-tree state."""
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()
    status = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=normal"], cwd=repo_dir, text=True
    )
    return {"commit": commit, "dirty": bool(status.strip())}


def save_run_config(config: Config, run_dir: str | Path, *, repo_dir: str | Path = ".") -> Path:
    """Save the effective settings and Git provenance to run_dir/config.yaml."""
    snapshot = {"config": config, "git": git_provenance(repo_dir)}
    path = Path(run_dir) / "config.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(snapshot, sort_keys=False), encoding="utf-8")
    return path
