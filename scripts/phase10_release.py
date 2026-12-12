"""Download a verified EXP-24 checkpoint or stage the original project artifact locally."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

EXP24_SHA256 = "b70db50e623297b45e72360906625cbdba1facc97e4214ecfd5309f759b928f5"
ARCHIVE = Path("phase10-colab-d")
SOURCE = (
    ARCHIVE
    / "hwil-phase10/runs/phase10-language-v2-canonical"
    / "pixels_speed_language_v2-pixels/seed0/best.pt"
)
ASSET_NAME = "exp24-seed0-best.pt"


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require_https(url: str) -> None:
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username is not None:
        raise ValueError("Use an HTTPS release asset URL without embedded credentials.")


class HTTPSRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        require_https(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download_checkpoint(url: str, sha256: str, output: Path) -> Path:
    """Verify the cached file or atomically install a verified download."""
    url = url.strip()
    require_https(url)
    sha256 = sha256.strip().lower()
    if re.fullmatch(r"[a-f0-9]{64}", sha256) is None:
        raise ValueError("Checkpoint SHA-256 must contain exactly 64 hexadecimal characters.")
    if output.is_file() and file_sha256(output) == sha256:
        return output

    output.parent.mkdir(parents=True, exist_ok=True)
    opener = build_opener(HTTPSRedirectHandler())
    with NamedTemporaryFile(dir=output.parent, suffix=".part", delete=False) as temporary:
        incoming = Path(temporary.name)
    try:
        with opener.open(url, timeout=30) as response, incoming.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        actual = file_sha256(incoming)
        if actual != sha256:
            raise ValueError(f"Checkpoint SHA-256 mismatch (expected {sha256}, received {actual}).")
        incoming.replace(output)
    finally:
        incoming.unlink(missing_ok=True)
    return output


def require_outside_git(directory: Path) -> None:
    result = subprocess.run(
        ["git", "-C", str(directory), "rev-parse", "--show-toplevel"],
        capture_output=True,
        check=False,
    )
    if result.returncode == 0:
        raise ValueError(f"Choose a staging directory outside Git worktrees: {directory}")


def stage_checkpoint(data_root: Path, output: Path) -> Path:
    """Copy the recorded EXP-24 seed 0 checkpoint and describe its provenance."""
    from hwil.train import load_checkpoint

    data_root = data_root.resolve(strict=True)
    source = (data_root / SOURCE).resolve(strict=True)
    if not source.is_relative_to(data_root):
        raise ValueError("The archived checkpoint must be inside the project data root.")
    require_outside_git(source.parent)
    output = output.parent.resolve(strict=True) / output.name
    require_outside_git(output.parent)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new staging directory: {output}")

    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary)
        asset = staged / ASSET_NAME
        shutil.copyfile(source, asset)
        actual = file_sha256(asset)
        if actual != EXP24_SHA256:
            raise ValueError(f"Archived checkpoint SHA-256 mismatch: {actual}")

        _, checkpoint = load_checkpoint(asset)
        manifest = {
            "experiment": "EXP-24",
            "asset": ASSET_NAME,
            "sha256": actual,
            "bytes": asset.stat().st_size,
            "project_data_source": SOURCE.as_posix(),
            "project_data_run_log": (ARCHIVE / "p10d.log").as_posix(),
            "project_data_training_metrics": SOURCE.with_name("final_metrics.json").as_posix(),
            "training_git": checkpoint["git"],
            "training_seed": checkpoint["run_config"]["seed"],
            "best_epoch": checkpoint["best_epoch"],
            "model_class": checkpoint["model_class"],
            "data_version": checkpoint["data_version"],
            "split_sha256": checkpoint["split_file_sha256"],
            "tokenizer": checkpoint["tokenizer"]["version"],
        }
        (staged / "provenance.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        staged.rename(output)
    return output / ASSET_NAME


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    download = subparsers.add_parser("download", help="Verify and cache an HTTPS release asset")
    download.add_argument("--url", required=True)
    download.add_argument("--sha256", default=EXP24_SHA256)
    download.add_argument("--out", type=Path, required=True)
    stage = subparsers.add_parser("stage", help="Copy the official seed 0 artifact outside Git")
    stage.add_argument("--data-root", type=Path, default=os.environ.get("HWIL_DATA_ROOT"))
    stage.add_argument(
        "--out", type=Path, required=True, help="New directory with an existing parent"
    )
    args = parser.parse_args()

    try:
        if args.action == "download":
            path = download_checkpoint(args.url, args.sha256, args.out)
        else:
            if args.data_root is None:
                parser.error("set HWIL_DATA_ROOT or provide --data-root")
            path = stage_checkpoint(args.data_root, args.out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Verified checkpoint: {path}")


if __name__ == "__main__":
    main()
