"""Evaluate IDM/MOBIL and learned waypoint policies in closed loop on held-out seeds."""

import argparse
import csv
import multiprocessing as mp
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from functools import cache, partial
from pathlib import Path
from time import perf_counter

import torch

from hwil.config import Config, load_config, resolve_data_root, save_run_config
from hwil.dataset import Normalizer, compute_file_sha256, load_dataset_metadata
from hwil.eval import evaluate_episode, held_out_seeds, load_eval_config
from hwil.eval_report import DISPLAY_NAMES, POLICIES, write_report
from hwil.pixels import PIXEL_POLICY_TYPES
from hwil.pretrained import FrozenSiglip
from hwil.train import load_checkpoint

REPO_DIR = Path(__file__).resolve().parents[1]
type Job = tuple[str, str, int | None, int]


def _checkpoint_path(config: Config, data_root: Path, policy: str, seed: int) -> Path:
    runs_subdir = config["evaluation"].get("runs_subdir", "")
    return data_root / "runs" / runs_subdir / policy / f"seed{seed}" / "best.pt"


def _validate_checkpoints(
    config: Config, data_root: Path, dataset_dir: Path, policies: tuple[str, ...]
) -> Config:
    split_hash = compute_file_sha256(dataset_dir / "splits" / "split.json")
    expected_norm = Normalizer.load(dataset_dir / "splits" / "normalizer.json").to_dict()
    hashes = {}
    for policy in policies:
        if policy == "expert":
            continue
        for seed in config["evaluation"]["training_seeds"]:
            path = _checkpoint_path(config, data_root, policy, seed)
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            run = checkpoint["run_config"]
            if (
                checkpoint["data_version"] != config["data"]["version"]
                or checkpoint["split_file_sha256"] != split_hash
                or checkpoint["normalization_stats"] != expected_norm
                or checkpoint["model_config"]["model"]["type"] != policy
                or checkpoint["model_config"]["sequence"] != config["sequence"]
                or run["data"]["neighbors"] != config["data"]["neighbors"]
                or run["seed"] != seed
            ):
                raise ValueError(f"Checkpoint does not match evaluation data or settings: {path}")
            if policy in PIXEL_POLICY_TYPES:
                observation = config["traffic_envs"]["normal"]["config"]["observation"]
                # The resolved checkpoint YAML serializes the HighwayEnv tuple as a list.
                expected = {**observation}
                expected["observation_shape"] = list(observation["observation_shape"])
                if run["env"]["config"]["observation"] != expected:
                    raise ValueError(
                        f"Checkpoint observation does not match pixel settings: {path}"
                    )
            hashes[str(path.relative_to(data_root))] = compute_file_sha256(path)
    return {"split_sha256": split_hash, "checkpoint_sha256": hashes}


@cache
def _load_policy(path: Path) -> tuple[torch.nn.Module, Normalizer, Config]:
    model, checkpoint = load_checkpoint(path)
    return model, Normalizer.from_dict(checkpoint["normalization_stats"]), checkpoint["run_config"]


@cache
def _vision_encoder(model_id: str, revision: str, precision: str, device: str) -> FrozenSiglip:
    return FrozenSiglip(
        {"model_id": model_id, "revision": revision, "precision": precision}, device
    )


def _run_job(config: Config, data_root: Path, job: Job) -> Config:
    traffic, policy, training_seed, seed = job
    env = config["traffic_envs"][traffic]
    learned = None
    encoder = None
    if training_seed is not None:
        env = {**env, "config": {**env["config"], "action": config["learned_action"]}}
        model, normalizer, run = _load_policy(
            _checkpoint_path(config, data_root, policy, training_seed)
        )
        learned = model, normalizer
        if run.get("model", {}).get("vision_embedding_dim"):
            settings = run["pretrained"]
            encoder = _vision_encoder(
                settings["model_id"],
                settings["revision"],
                settings["precision"],
                config["evaluation"]["pretrained_device"],
            )
    metrics = evaluate_episode(
        {**config, "env": env}, seed, learned, vision_encoder=encoder.vision if encoder else None
    )
    return {
        "traffic": traffic,
        "policy": policy,
        "training_seed": training_seed,
        "seed": seed,
        **metrics,
    }


def _single_torch_thread() -> None:
    torch.set_num_threads(1)


def _run_jobs(config: Config, data_root: Path, jobs: list[Job]) -> Iterator[Config]:
    run = partial(_run_job, config, data_root)
    workers = config["evaluation"]["workers"]
    if workers == 1:
        previous_threads = torch.get_num_threads()
        _single_torch_thread()
        try:
            yield from map(run, jobs)
        finally:
            _load_policy.cache_clear()
            _vision_encoder.cache_clear()
            torch.set_num_threads(previous_threads)
        return
    if "forkserver" in mp.get_all_start_methods():
        # Share read-only imports without forking a process that has started PyTorch work.
        mp.set_forkserver_preload(["hwil.eval"])
        context = mp.get_context("forkserver")
    else:
        context = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=context, initializer=_single_torch_thread
    ) as pool:
        yield from pool.map(run, jobs)


def run_evaluation(config: Config, data_root: Path, results_dir: Path) -> Path:
    """Write an auditable run directory and aggregate results."""
    started = perf_counter()
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    version = config["data"]["version"]
    run_dir = data_root / "eval" / f"closed_loop_{version}_{timestamp}"
    dataset_dir = data_root / "datasets" / version
    policies = tuple(config["evaluation"].get("policies", POLICIES))
    if not policies or len(set(policies)) != len(policies) or set(policies) - DISPLAY_NAMES.keys():
        raise ValueError("Evaluation requires distinct supported policy names")
    observation = config["traffic_envs"]["normal"]["config"]["observation"]
    if any(
        (policy in PIXEL_POLICY_TYPES) != (observation["type"] == "GrayscaleObservation")
        for policy in policies
        if policy != "expert"
    ):
        raise ValueError("Evaluation observation must match the learned policy input")
    metadata = load_dataset_metadata(dataset_dir)
    start, count = (config["evaluation"][key] for key in ("seed_start", "episodes"))
    seeds = held_out_seeds(start, count, (entry["seed"] for entry in metadata["episodes"]))
    provenance = _validate_checkpoints(config, data_root, dataset_dir, policies)
    snapshot = save_run_config({**config, **provenance}, run_dir, repo_dir=REPO_DIR)
    git = load_config(snapshot)["git"]
    jobs = [
        (traffic, policy, training_seed, seed)
        for seed in seeds
        for traffic in config["traffic_envs"]
        for policy in policies
        for training_seed in (
            [None] if policy == "expert" else config["evaluation"]["training_seeds"]
        )
    ]
    print(f"Running {len(jobs)} episodes from {git['commit'][:7]} into {run_dir}", flush=True)
    rows = []
    with (run_dir / "episodes.csv").open("w", encoding="utf-8", newline="") as stream:
        for row in _run_jobs(config, data_root, jobs):
            if not rows:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            rows.append(row)
            if len(rows) % 100 == 0:
                stream.flush()
                print(
                    f"{len(rows)}/{len(jobs)} episodes in {perf_counter() - started:.1f}s",
                    flush=True,
                )
    elapsed = perf_counter() - started
    (run_dir / "wall_clock_seconds.txt").write_text(f"{elapsed:.6f}\n", encoding="utf-8")
    write_report(rows, results_dir, config, git["commit"], elapsed)
    print(f"Completed {len(rows)} episodes in {elapsed:.2f}s", flush=True)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="Path to evaluation YAML")
    parser.add_argument("--results-dir", type=Path, default=REPO_DIR / "results")
    args = parser.parse_args()
    run_evaluation(load_eval_config(args.config), resolve_data_root(), args.results_dir)


if __name__ == "__main__":
    main()
